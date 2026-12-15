using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Slime
{
    public class Reconstruction
    {
        [BurstCompile]
        public struct CalcBoundsJob : IJob
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [WriteOnly] public NativeArray<float3> Bounds;

            public void Execute()
            {
                float3 min = new float3(float.MaxValue);
                float3 max = new float3(float.MinValue);
                for (int i = 1; i < Ps.Length; ++i)
                {
                    min = math.min(min, Ps[i].Position);
                    max = math.max(max, Ps[i].Position);
                }

                Bounds[0] = min;
                Bounds[1] = max;
            }
        }

        /// <summary>
        /// Mean position, droplet radius and the raw covariance of every particle from a single
        /// neighbourhood pass. The covariance is accumulated as second moments about the particle's
        /// own position, so it comes out of the same loop as the mean instead of costing a second
        /// 27-cell sweep.
        /// </summary>
        [BurstCompile]
        public struct ComputeMeanPosJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;

            [WriteOnly] public NativeArray<Particle> MeanPos;
            // Raw covariance about the particle itself; ComputeCovarianceJob turns it into GMatrix.
            [WriteOnly] public NativeArray<float4x4> GMatrix;
            // Per particle: radius of the droplet added around it, 0 when it renders on its own.
            [WriteOnly] public NativeArray<float> DropletRadius;
            public float IsolatedDropletRadius;
            public bool ComputeCovariance;

            public void Execute(int i)
            {
                Particle p = Ps[i];
                float3 pos = p.Position;
                int3 coord = PBF_Utils.GetCoord(pos);
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                float rho = 0.0f;
                float3 posSum = float3.zero;
                float3x3 secondMoment = float3x3.zero;
                int neighbours = 0;
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 range = PBF_Utils.GetCellRange(coord + math.int3(dx, dy, dz), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        float3 neighborPos = Ps[j].Position;
                        float3 dir = neighborPos - pos;
                        float r2 = math.lengthsq(dir);
                        if (r2 > PBF_Utils.h2) continue;

                        float w = PBF_Utils.SmoothingKernelPoly6(r2);
                        rho += w;
                        posSum += dir * w;
                        if (ComputeCovariance) secondMoment += OutDot(dir) * w;
                        if (r2 > 1e-10f) neighbours++;
                    }
                }

                p.Position = rho > 1e-5f ? pos + posSum / rho : pos;
                MeanPos[i] = p;

                // sum of w*(d - mean)^T(d - mean) with mean = posSum/rho expands to
                // secondMoment - posSum*posSum^T / rho; offsets stay small, so this is well conditioned
                float3x3 cov = rho > 1e-5f ? secondMoment - OutDot(posSum) / rho : float3x3.zero;
                GMatrix[i] = new float4x4(new float4(cov.c0, 0f), new float4(cov.c1, 0f), new float4(cov.c2, 0f),
                    new float4(0f, 0f, 0f, 1f));

                // A particle with fewer than three neighbours cannot lift the density field to the
                // surface threshold by itself, so it gets a droplet that shrinks with each neighbour.
                int missing = PBF_Utils.DropletNeighbours - neighbours;
                DropletRadius[i] = missing > 0 ? IsolatedDropletRadius * missing / PBF_Utils.DropletNeighbours : 0f;
            }

            private static float3x3 OutDot(float3 a)
            {
                return new float3x3(
                    a.x * a.x, a.x * a.y, a.x * a.z,
                    a.y * a.x, a.y * a.y, a.y * a.z,
                    a.z * a.x, a.z * a.y, a.z * a.z
                );
            }
        }

        /// <summary>
        /// Turns the raw covariance written by <see cref="ComputeMeanPosJob"/> into the anisotropy
        /// matrix the splat uses. No neighbourhood access, so it is a pure per-particle post pass.
        /// </summary>
        [BurstCompile]
        public struct ComputeCovarianceJob : IJobParallelFor
        {
            public NativeArray<float4x4> GMatrix;

            public void Execute(int i)
            {
                float4x4 raw = GMatrix[i];
                float3x3 cov = new float3x3(raw.c0.xyz, raw.c1.xyz, raw.c2.xyz);

                // A lone (or twice stacked) particle has a zero covariance; dividing by its zero
                // trace would give NaN, which silently drops all of its density from the splat
                float trace = cov.c0.x + cov.c1.y + cov.c2.z;
                cov = trace > 1e-8f ? cov * (3.0f / trace) : float3x3.identity;
                Eigen.EVD_Jacobi(cov, out float3 lambda, out float3x3 V);
                float3 lambdaClamped = 1.0f / math.max(lambda, 0.1f);
                cov = math.mul(V,
                    math.mul(new float3x3(lambdaClamped.x, 0, 0, 0, lambdaClamped.y, 0, 0, 0, lambdaClamped.z),
                        math.transpose(V)));
                cov /= (cov.c0.x + cov.c1.y + cov.c2.z) / 3.0f;

                GMatrix[i] = new float4x4(
                    cov.c0.x, cov.c0.y, cov.c0.z, 0,
                    cov.c1.x, cov.c1.y, cov.c1.z, 0,
                    cov.c2.x, cov.c2.y, cov.c2.z, 0,
                    0, 0, 0, 1
                );
            }
        }

        /// <summary>
        /// Clears the blocks allocated this step. AllocateBlockJob hands out contiguous offsets
        /// (0 .. blockCount-1) * GridSize, so the live part of the grid is a single run of
        /// blockCount * GridSize floats and one memset covers it; cells past that are only ever read
        /// through GridLut, so unallocated space does not need clearing.
        /// </summary>
        [BurstCompile]
        public unsafe struct ClearGridBlocksJob : IJob
        {
            [WriteOnly] public NativeArray<float> Grid;
            public int BlockCount;

            public void Execute()
            {
                UnsafeUtility.MemClear(Grid.GetUnsafePtr(), BlockCount * PBF_Utils.GridSize * sizeof(float));
            }
        }

        [BurstCompile]
        public struct AllocateBlockJob : IJob
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            public NativeHashMap<int3, int> GridLut;
            public float3 MinPos;

            public void Execute()
            {
                int ptr = 0;
                for (int i = 0; i < Ps.Length; ++i)
                {
                    // Splat writes the cells within 2 voxels (h) of the particle, so this is the exact
                    // block range that can hold density. Per particle rather than per cell run: a run's
                    // union needs up to 3 blocks per axis (27 per isolated particle), this needs 2 (8).
                    int3 cell = (int3)math.floor((Ps[i].Position - MinPos) / PBF_Utils.CellSize);
                    int3 blockMin = (cell - 2) >> 2;
                    int3 blockMax = (cell + 2) >> 2;
                    for (int bz = blockMin.z; bz <= blockMax.z; ++bz)
                    for (int by = blockMin.y; by <= blockMax.y; ++by)
                    for (int bx = blockMin.x; bx <= blockMax.x; ++bx)
                    {
                        int3 key = new int3(bx, by, bz);
                        // TryAdd probes once; ContainsKey followed by TryAdd probed twice per candidate.
                        if (GridLut.TryAdd(key, ptr * PBF_Utils.GridSize)) ptr++;
                    }
                }
            }
        }

        [BurstCompile]
        public struct ColorBlockJob : IJob
        {
            [ReadOnly] public NativeArray<int3> Keys;
            public NativeArray<int4> Blocks;
            [WriteOnly] public NativeArray<int> BlockColors;

            public void Execute()
            {
                int blockNum = Keys.Length;
                for (int i = 0; i < blockNum; i++)
                {
                    int3 key = Keys[i];
                    int color = (key.x & 1) | (key.y & 1) << 1 | (key.z & 1) << 2;
                    Blocks[i] = new int4(key, color);
                }

                Blocks.Slice(0, blockNum).Sort(new PBF_Utils.BlockComparer());
                int cur = -1;
                for (int i = 0; i < blockNum; i++)
                {
                    int color = Blocks[i].w;
                    if (color == cur) continue;
                    BlockColors[color] = i;
                    cur = color;
                }

                BlockColors[8] = blockNum;
            }
        }

        [BurstCompile]
        public struct DensitySplatColoredJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<float4x4> GMatrix;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [ReadOnly] public NativeSlice<int4> ColorKeys;
            [NativeDisableParallelForRestriction] public NativeArray<float> Grid;
            public bool UseAnisotropic;
            public float3 MinPos;

            public void Execute(int i)
            {
                int3 block = ColorKeys[i].xyz;
                int3 basePos = PBF_Utils.GetCoord(MinPos);
                int3 blockMin = (block * 2) + basePos;
                int3 blockMax = (block * 2 + 1) + basePos;
                var tempBlock = new NativeArray<float>(8 * 8 * 8, Allocator.Temp);
                int3 tempBlockMin = block * 4 - 2;
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];

                for (int z = blockMin.z; z <= blockMax.z; ++z)
                for (int y = blockMin.y; y <= blockMax.y; ++y)
                for (int x = blockMin.x; x <= blockMax.x; ++x)
                {
                    int2 range = PBF_Utils.GetCellRange(new int3(x, y, z), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        Particle p = Ps[j];
                        float3 relativePos = p.Position - MinPos;
                        int3 centerCoord = (int3)math.floor(relativePos / PBF_Utils.CellSize);
                        for (int dz = -2; dz <= 2; ++dz)
                        for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx)
                        {
                            int3 coord = centerCoord + new int3(dx, dy, dz);
                            if (math.any(coord - tempBlockMin < 0) || math.any(coord - tempBlockMin >= 8))
                                continue;

                            float3 cellCenter = (0.5f + (float3)coord) * PBF_Utils.CellSize;
                            float3 dir = cellCenter - relativePos;

                            if (UseAnisotropic)
                                dir = math.mul((float3x3)GMatrix[j], dir);

                            float r2 = math.lengthsq(dir);
                            if (r2 > PBF_Utils.h2) continue;

                            tempBlock[GetTempIndex(coord - tempBlockMin)] += PBF_Utils.SmoothingKernelPoly6(r2);
                        }
                    }
                }

                for (int gz = 0; gz < 4; ++gz)
                for (int gy = 0; gy < 4; ++gy)
                for (int gx = 0; gx < 4; ++gx)
                {
                    int3 key = (tempBlockMin + new int3(gx * 2, gy * 2, gz * 2)) >> 2;
                    if (!GridLut.ContainsKey(key))
                        continue;
                    var offset = GridLut[key];

                    for (int lz = 0; lz < 2; ++lz)
                    for (int ly = 0; ly < 2; ++ly)
                    for (int lx = 0; lx < 2; ++lx)
                    {
                        int3 localCoord = new int3(gx * 2 + lx, gy * 2 + ly, gz * 2 + lz);
                        int3 coord = tempBlockMin + localCoord - key * 4;
                        Grid[offset + GetLocalIndex(coord)] += tempBlock[GetTempIndex(localCoord)];
                    }
                }

                tempBlock.Dispose();
            }

            private int GetLocalIndex(int3 coord)
            {
                return (coord.x & 3) + 4 * ((coord.y & 3) + 4 * (coord.z & 3));
            }

            private int GetTempIndex(int3 coord)
            {
                return coord.x + 8 * (coord.y + 8 * coord.z);
            }
        }

        [BurstCompile]
        public struct DensityProjectionJob : IJob
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<float4x4> GMatrix;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            public NativeArray<float> Grid;
            public bool UseAnisotropic;
            public float3 MinPos;

            public void Execute()
            {
                for (int i = 0; i < Ps.Length; ++i)
                {
                    Particle p = Ps[i];
                    float3 relativePos = p.Position - MinPos;
                    int3 centerCoord = (int3)math.floor(relativePos / PBF_Utils.CellSize);
                    for (int dz = -2; dz <= 2; ++dz)
                    for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx)
                    {
                        int3 coord = centerCoord + new int3(dx, dy, dz);

                        int3 key = coord / 4;
                        var offset = GridLut[key];

                        float3 cellCenter = (0.5f + (float3)coord) * PBF_Utils.CellSize;
                        float3 dir = cellCenter - relativePos;

                        if (UseAnisotropic)
                            dir = math.mul((float3x3)GMatrix[i], dir);

                        float r2 = math.lengthsq(dir);
                        if (r2 > PBF_Utils.h2) continue;

                        float density = PBF_Utils.SmoothingKernelPoly6(r2);
                        Grid[offset + GetLocalIndex(coord)] += density;
                    }
                }
            }

            private int GetLocalIndex(int3 coord)
            {
                return (coord.x & 3) + 4 * ((coord.y & 3) + 4 * (coord.z & 3));
            }
        }

        [BurstCompile]
        public struct DensityProjectionParallelJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<float4x4> GMatrix;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [ReadOnly] public NativeSlice<int3> Keys;

            // Every block owns its 64 slots and ClearGridJob zeroed them, so the splat accumulates
            // straight into the grid instead of into a per-block scratch buffer.
            [NativeDisableParallelForRestriction]
            public NativeArray<float> Grid;

            public bool UseAnisotropic;
            public float3 MinPos;

            public void Execute(int i)
            {
                int3 block = Keys[i];
                int3 basePos = PBF_Utils.GetCoord(MinPos);
                int3 blockMin = (block * 2) + basePos;

                var offset = GridLut[block];
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                for (int z = -1; z < 3; ++z)
                for (int y = -1; y < 3; ++y)
                for (int x = -1; x < 3; ++x)
                {
                    int2 range = PBF_Utils.GetCellRange(blockMin + math.int3(x, y, z), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        Particle p = Ps[j];
                        float3 relativePos = p.Position - MinPos;
                        for (int gz = math.max(0, z * 2 - 2); gz < math.min(4, z * 2 + 4); ++gz)
                        for (int gy = math.max(0, y * 2 - 2); gy < math.min(4, y * 2 + 4); ++gy)
                        for (int gx = math.max(0, x * 2 - 2); gx < math.min(4, x * 2 + 4); ++gx)
                        {
                            int3 coord = (block << 2) + new int3(gx, gy, gz);
                            float3 cellCenter = (0.5f + (float3)coord) * PBF_Utils.CellSize;
                            float3 dir = cellCenter - relativePos;

                            if (UseAnisotropic)
                                dir = math.mul((float3x3)GMatrix[j], dir);

                            float r2 = math.lengthsq(dir);
                            if (r2 > PBF_Utils.h2) continue;

                            Grid[offset + GetLocalIndex(gx, gy, gz)] += PBF_Utils.SmoothingKernelPoly6(r2);
                        }
                    }
                }
            }

            private int GetLocalIndex(int x, int y, int z)
            {
                return (x & 3) + 4 * ((y & 3) + 4 * (z & 3));
            }
        }

        /// <summary>
        /// Collects the distinct blocks that hold at least one droplet particle. DropletJob only has
        /// to visit those, so an intact slime no longer pays the 4x4x4 cell gather for every block.
        /// </summary>
        [BurstCompile]
        public struct CollectDropletBlocksJob : IJob
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<float> DropletRadius;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            public NativeHashSet<int3> Seen;
            public NativeList<int3> DropletKeys;
            public float3 MinPos;

            public void Execute()
            {
                Seen.Clear();
                DropletKeys.Clear();
                for (int i = 0; i < Ps.Length; i++)
                {
                    if (DropletRadius[i] <= 0f) continue;

                    // Same block range AllocateBlockJob reserved for this particle: the droplet
                    // reaches two voxels, so only these blocks can receive its density.
                    int3 cell = (int3)math.floor((Ps[i].Position - MinPos) / PBF_Utils.CellSize);
                    int3 blockMin = (cell - 2) >> 2;
                    int3 blockMax = (cell + 2) >> 2;
                    for (int bz = blockMin.z; bz <= blockMax.z; ++bz)
                    for (int by = blockMin.y; by <= blockMax.y; ++by)
                    for (int bx = blockMin.x; bx <= blockMax.x; ++bx)
                    {
                        int3 key = new int3(bx, by, bz);
                        if (!GridLut.ContainsKey(key)) continue;
                        if (Seen.Add(key)) DropletKeys.Add(key);
                    }
                }
            }
        }

        /// <summary>
        /// Adds a ball of density around every particle whose DropletRadius is positive. Their own
        /// kernel peaks far below the surface threshold, so without this a fragment of one or two
        /// particles is simulated but has no surface. Runs after the blur and writes only the blurred
        /// grid the surface is extracted from, so the gameplay field read by the component pass, the
        /// controllers and the particle ids stays the plain splat result. The ball is scaled to
        /// Threshold, so its surface sits at DropletRadius for any threshold.
        /// </summary>
        [BurstCompile]
        public struct DropletJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            [ReadOnly] public NativeArray<float> DropletRadius;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            // Only the blocks CollectDropletBlocksJob found, not every block of the slime.
            [ReadOnly] public NativeArray<int3> Keys;

            [NativeDisableParallelForRestriction] public NativeArray<float> BlurredGrid;

            public float Threshold;
            public float3 MinPos;

            public void Execute(int i)
            {
                int3 block = Keys[i];
                int3 firstCell = block * 2 + PBF_Utils.GetCoord(MinPos);
                int offset = GridLut[block];
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];

                // same particle gather as DensityProjectionParallelJob: the cells touching this block
                for (int z = -1; z < 3; ++z)
                for (int y = -1; y < 3; ++y)
                for (int x = -1; x < 3; ++x)
                {
                    int2 range = PBF_Utils.GetCellRange(firstCell + math.int3(x, y, z), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        float radius = DropletRadius[j];
                        if (radius <= 0f) continue;

                        // kernel shape, rescaled so the field equals Threshold at exactly `radius`
                        float edge = 1f - radius * radius / PBF_Utils.h2;
                        float norm = Threshold / (edge * edge * edge);
                        float3 relativePos = Ps[j].Position - MinPos;

                        for (int c = 0; c < PBF_Utils.GridSize; c++)
                        {
                            int3 coord = (block << 2) + new int3(c & 3, (c >> 2) & 3, (c >> 4) & 3);
                            float3 dir = (0.5f + (float3)coord) * PBF_Utils.CellSize - relativePos;
                            float v = 1f - math.lengthsq(dir) / PBF_Utils.h2;
                            if (v <= 0f) continue;

                            float density = norm * v * v * v;
                            BlurredGrid[offset + c] += density;
                        }
                    }
                }
            }
        }

        [BurstCompile]
        public unsafe struct GridBlurJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<int3> Keys;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<float> GridRead;

            [WriteOnly, NativeDisableParallelForRestriction]
            public NativeArray<float> GridWrite;

            // sum of the 3x3x3 weights 1 - 0.5*|d|: 1 + 6*0.5 + 12*(1-0.5*sqrt2) + 8*(1-0.5*sqrt3)
            private const float WeightSum = 1f + 3f + 12f * (1f - 0.5f * 1.41421356f) + 8f * (1f - 0.5f * 1.73205081f);

            public void Execute(int i)
            {
                int3 key = Keys[i];

                if (!GridLut.TryGetValue(key, out int offset))
                    return;

                float* block = stackalloc float[6 * 6 * 6];
                // stackalloc is not zeroed, and a neighbour block that was never allocated is
                // skipped below, so its share of the window would still hold whatever the previous
                // iteration left on the stack. Those cells have to read as "no density", otherwise
                // the blur folds stale garbage into the field and the surface breaks apart.
                UnsafeUtility.MemClear(block, 6 * 6 * 6 * sizeof(float));

                // The blur reads coords [key*4-1, key*4+5): six cells per axis. A neighbour at offset
                // d only contributes the local cells of its own block that land inside that window
                // (d=-1 -> j=3, d=0 -> j=0..3, d=1 -> j=0), so the inner loops stay inside those
                // instead of walking all 64 cells of all 27 blocks and discarding most of them.
                int3 minCoord = key * 4 - 1;
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int3 nKey = key + new int3(dx, dy, dz);
                    if (!GridLut.TryGetValue(nKey, out int nOff)) continue;

                    int lz0 = dz < 0 ? 3 : 0, lz1 = dz > 0 ? 0 : 3;
                    int ly0 = dy < 0 ? 3 : 0, ly1 = dy > 0 ? 0 : 3;
                    int lx0 = dx < 0 ? 3 : 0, lx1 = dx > 0 ? 0 : 3;
                    for (int lz = lz0; lz <= lz1; ++lz)
                    for (int ly = ly0; ly <= ly1; ++ly)
                    for (int lx = lx0; lx <= lx1; ++lx)
                    {
                        int3 coord = (nKey << 2) + new int3(lx, ly, lz) - minCoord;
                        block[GetBlockIndex(coord)] = GridRead[nOff + lx + 4 * (ly + 4 * lz)];
                    }
                }

                for (int j = 0; j < PBF_Utils.GridSize; j++)
                {
                    int3 coord = GetLocalCoord(j) + 1;

                    float sum = 0;
                    for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        sum += block[GetBlockIndex(coord + new int3(dx, dy, dz))];

                    GridWrite[offset + j] = sum / WeightSum;
                }
            }

            private static int3 GetLocalCoord(int index)
            {
                return new int3(index & 3, (index >> 2) & 3, (index >> 4) & 3);
            }

            private static int GetBlockIndex(int3 coord)
            {
                return coord.x + 6 * (coord.y + 6 * coord.z);
            }
        }
    }
}
