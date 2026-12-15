using System.Collections.Generic;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Slime
{
    public struct Particle 
    {
        public float3 Position;
        public int ID;
    }
    
    public struct ParticleController
    {
        public float3 Center;
        public float Radius;
        public float3 Velocity;
        public float Concentration;
    }
    
    public struct MyBoxCollider
    {
        public float3 Center;
        public float3 Extent;
    }

    public static class PBF_Utils
    {
        public const int Width = 16;
        public const int Num = Width * Width * Width / 2;
        public const int BubblesCount = 2048;
        public const float PredictStep = 0.02f;
        public const float DeltaTime = 0.02f;
        public const float TargetDensity = 1.5f;
        public const int GridSize = 4 * 4 * 4;
        public const int GridNum = 768;
        // Particles with fewer neighbours than this get a droplet in the surface reconstruction
        public const int DropletNeighbours = 3;

        public const float h = 1.0f;
        public const float h2 = h * h;
        public const float CellSize = 0.5f * h;
        public const float Mass = 1.0f;
        public const float Scale = 0.1f;
        public const float InvScale = 10f;
    
        public struct Int2Comparer : IComparer<int2>
        {
            public int Compare(int2 lhs, int2 rhs) => lhs.x - rhs.x;
        }
        public struct BlockComparer : IComparer<int4>
        {
            public int Compare(int4 lhs, int4 rhs) => lhs.w - rhs.w;
        }

        public const int CellTableCap = 64;

        public static int3 GetCoord(float3 pos)
        {
            return (int3)math.floor(pos / h);
        }

        /// <summary>
        /// Slot of a cell in the dense table. The table is a spatial hash with period cellDims: a
        /// cell outside the window wraps onto a slot another cell may already own. Every caller
        /// filters the candidates it gets back by distance, so an aliased candidate only costs a
        /// little work. Dropping the cell instead - which is what this used to do - left every
        /// particle without neighbours the moment one outlier stretched the window past
        /// CellTableCap, and the whole slime fell apart into one blob per cell.
        /// </summary>
        public static int CellTableIndex(int3 cell, int3 cellMin, int3 cellDims)
        {
            int3 local = cell - cellMin;
            local = ((local % cellDims) + cellDims) % cellDims;
            return local.x + cellDims.x * (local.y + cellDims.y * local.z);
        }

        public static int2 GetCellRange(int3 cell, int3 cellMin, int3 cellDims, NativeArray<int2> cellTable)
        {
            return cellTable[CellTableIndex(cell, cellMin, cellDims)];
        }
    
        private const float KernelPoly6 = 315 / (64 * math.PI * h2 * h2 * h2 * h2 * h);

        public static float SmoothingKernelPoly6(float r2)
        {
            if (r2 < h2)
            {
                float v = h2 - r2;
                return v * v * v * KernelPoly6;
            }
            return 0;
        }
    
        public static float SmoothingKernelPoly6(float dst, float radius)
        {
            if (dst < radius)
            {
                float scale = 315 / (64 * math.PI * math.pow(radius, 9));
                float v = radius * radius - dst * dst;
                return v * v * v * scale;
            }
            return 0;
        }
    
        private const float Spiky3 = 15 / (h2*h2*h2 * math.PI);
        public static float DerivativeSpikyPow3(float r)
        {
            if (r <= h)
            {
                float v = h - r;
                return -v * v * 3 * Spiky3;
            }
            return 0;
        }
        public static float DerivativeSpikyPow3(float dst, float radius)
        {
            if (dst <= radius)
            {
                float scale = 45 / (math.pow(radius, 6) * math.PI);
                float v = radius - dst;
                return -v * v * scale;
            }
            return 0;
        }
        public static float SpikyKernelPow3(float r)
        {
            if (r < h)
            {
                float v = h - r;
                return v * v * v * Spiky3;
            }
            return 0;
        }
        private static float SpikyKernelPow3(float dst, float radius)
        {
            if (dst < radius)
            {
                float scale = 15 / (math.PI * math.pow(radius, 6));
                float v = radius - dst;
                return v * v * v * scale;
            }
            return 0;
        }
    }

    public static class Simulation_PBF
    {
        [BurstCompile]
        public struct HashJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Ps;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [WriteOnly] public NativeArray<int2> Hashes;

            public void Execute(int i)
            {
                int3 coord = PBF_Utils.GetCoord(Ps[i].Position);
                // Sort by table slot rather than by cell coordinate: the run of one slot then holds
                // every particle that hashes into it, which is exactly the range BuildCellTableJob
                // writes. Keying by coordinate used to drop a run whose cell fell outside the
                // window, and with it every neighbour those particles had.
                Hashes[i] = math.int2(PBF_Utils.CellTableIndex(coord, CellBounds[0], CellBounds[1]), i);
            }
        }

        [BurstCompile]
        public struct CalcCellBoundsJob : IJob
        {
            [ReadOnly] public NativeArray<Particle> Ps;

            // [0] = min occupied cell coord, [1] = table dims per axis (span clamped to CellTableCap)
            [WriteOnly] public NativeArray<int3> CellBounds;

            public void Execute()
            {
                int3 min = math.int3(int.MaxValue);
                int3 max = math.int3(int.MinValue);
                for (int i = 0; i < Ps.Length; ++i)
                {
                    float3 pos = Ps[i].Position;
                    // A non-finite position floors to int.MinValue and would poison the bounds
                    if (!math.all(math.isfinite(pos))) continue;

                    int3 coord = PBF_Utils.GetCoord(pos);
                    min = math.min(min, coord);
                    max = math.max(max, coord);
                }

                CellBounds[0] = min;
                CellBounds[1] = math.clamp(max - min + 1, 1, PBF_Utils.CellTableCap);
            }
        }

        [BurstCompile]
        public unsafe struct BuildCellTableJob : IJob
        {
            [ReadOnly] public NativeArray<int2> Hashes;
            [ReadOnly] public NativeArray<int3> CellBounds;

            // Dense table: slot -> [start, end) into the hash-sorted index order.
            // Empty slots hold int2.zero. Index with PBF_Utils.GetCellRange.
            [WriteOnly] public NativeArray<int2> CellTable;

            public void Execute()
            {
                int3 cellDims = CellBounds[1];
                int count = cellDims.x * cellDims.y * cellDims.z;
                // The table is sized for CellTableCap^3 but only the occupied span is ever indexed,
                // so clear just that window instead of walking it cell by cell.
                UnsafeUtility.MemClear(CellTable.GetUnsafePtr(), count * sizeof(int2));

                // Hashes are sorted by slot, so a run is exactly one slot's particle range and the
                // key is the slot itself - no coordinate lookup, and nothing can fall outside.
                int currentKey = Hashes[0].x;
                int start = 0;
                for (int i = 1; i <= Hashes.Length; ++i)
                {
                    if (i < Hashes.Length && Hashes[i].x == currentKey) continue;

                    CellTable[currentKey] = new int2(start, i);

                    if (i < Hashes.Length)
                    {
                        currentKey = Hashes[i].x;
                        start = i;
                    }
                }
            }
        }

        [BurstCompile]
        public struct ShuffleJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<int2> Hashes;
            [ReadOnly] public NativeArray<Particle> PsRaw;
            [ReadOnly] public NativeArray<Particle> PsNew;
            [ReadOnly] public NativeArray<float3> Velocity;

            [WriteOnly] public NativeArray<float3> PosOld;
            [WriteOnly] public NativeArray<float3> PosPredict;
            [WriteOnly] public NativeArray<float3> VelocityOut;
            // The component id has to travel with the particle, otherwise the id that CCA wrote
            // into the old order is lost as soon as the particles are re-sorted.
            [WriteOnly] public NativeArray<int> IdOut;

            public void Execute(int i)
            {
                int id = Hashes[i].y;
                PosPredict[i] = PsNew[id].Position;
                PosOld[i] = PsRaw[id].Position;
                VelocityOut[i] = Velocity[id];
                IdOut[i] = PsRaw[id].ID;
            }
        }

        [BurstCompile]
        public struct ApplyForceJob : IJobParallelFor
        {
            [ReadOnly] public NativeList<ParticleController> Controllers;
            [ReadOnly] public NativeArray<Particle> Ps;
            [WriteOnly] public NativeArray<Particle> PsNew;
            public NativeArray<float3> Velocity;
            public float3 Gravity;

            public void Execute(int i)
            {
                Particle p = Ps[i];

                var velocity = Velocity[i] * 0.99f + Gravity * PBF_Utils.DeltaTime;
                if (p.ID >= 0 && p.ID < Controllers.Length)
                {
                    ParticleController cl = Controllers[p.ID];
                    // float3 toCenter = cl.Center + new float3(0, cl.Radius * 0.3f, 0) - p.Position;
                    // The lift is capped: a gather controller reaches across the whole scene, and
                    // 5% of that radius would put the target hundreds of units up in the sky.
                    float3 toCenter = cl.Center + new float3(0, math.min(cl.Radius * 0.05f, 1f), 0) - p.Position;
                    float len = math.length(toCenter);

                    if (len < cl.Radius)
                    {
                        // velocity += PBF_Utils.DeltaTime * 0.5f * math.max(0, 1 - len*len*0.01f) * MoveDir;
                        // Saturated: past len = 10 the raw factor exceeds 1 and lerp extrapolates
                        // away from the controller velocity, so a controller with a large radius -
                        // gather pulls from anywhere - would fling its particles apart instead.
                        velocity = math.lerp(cl.Velocity, velocity,
                            math.lerp(1, math.saturate(len * 0.1f), cl.Concentration * 0.002f));
                        velocity += cl.Concentration * PBF_Utils.DeltaTime * math.min(1, len) *
                                    math.normalizesafe(toCenter);
                    }
                }

                // A controller built from a component that still held a bad particle would otherwise
                // hand NaN to every particle it touches.
                if (!math.all(math.isfinite(velocity)))
                    velocity = float3.zero;

                p.Position += velocity * PBF_Utils.PredictStep;
                PsNew[i] = p;
                Velocity[i] = velocity;
            }
        }

        [BurstCompile]
        public struct ComputeLambdaJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> PosPredict;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [WriteOnly] public NativeArray<float> Lambda;

            public void Execute(int i)
            {
                float3 pos = PosPredict[i];
                int3 coord = PBF_Utils.GetCoord(pos);
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                float rho = 0.0f;
                float3 grad_i = float3.zero;
                float sigmaGrad = 0.0f;
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 range = PBF_Utils.GetCellRange(coord + math.int3(dx, dy, dz), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        if (i == j)
                            continue;

                        float3 dir = pos - PosPredict[j];
                        float r2 = math.lengthsq(dir);
                        if (r2 > PBF_Utils.h2) continue;

                        float r = math.sqrt(r2);
                        rho += PBF_Utils.SmoothingKernelPoly6(r2) / PBF_Utils.TargetDensity;
                        // Two particles predicted to the same spot give a zero direction, and
                        // math.normalize(0) is NaN. One NaN lambda is enough to take the whole
                        // surface down, because it spreads through every neighbour loop.
                        float3 grad_j = PBF_Utils.DerivativeSpikyPow3(r) / PBF_Utils.TargetDensity * math.normalizesafe(dir);
                        sigmaGrad += math.lengthsq(grad_j);
                        grad_i += grad_j;
                    }
                }

                sigmaGrad += math.dot(grad_i, grad_i);
                float c = math.max(-0.2f, rho / PBF_Utils.TargetDensity - 1.0f);
                float lambda = -c / (sigmaGrad + 1e-5f);
                Lambda[i] = math.isfinite(lambda) ? lambda : 0f;
            }
        }

        [BurstCompile]
        public struct ComputeDeltaPosJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> PosPredict;
            [ReadOnly] public NativeArray<float> Lambda;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [WriteOnly] public NativeArray<Particle> PsNew;
            // Component id carried through the sort by ShuffleJob. Writing 0 here used to make every
            // particle read Controllers[0] in ApplyForceJob, so the pull towards the blob - and the
            // player velocity with it - was anchored on whichever component happened to be id 0.
            [ReadOnly] public NativeArray<int> Id;
            private const float TensileDq = 0.25f * PBF_Utils.h;
            private const float TensileK = 0.1f;
            // private const int TensileN = 4;

            public void Execute(int i)
            {
                float3 position = PosPredict[i];
                float3 dp = float3.zero;
                float W_dp = PBF_Utils.SmoothingKernelPoly6(TensileDq * TensileDq);

                float lambda = Lambda[i];
                int3 coord = PBF_Utils.GetCoord(position);
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 range = PBF_Utils.GetCellRange(coord + math.int3(dx, dy, dz), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        if (i == j)
                            continue;

                        float3 dir = position - PosPredict[j];
                        float r2 = math.dot(dir, dir);
                        if (r2 >= PBF_Utils.h2) continue;

                        float r = math.sqrt(r2);
                        // Coincident particles give a zero direction; normalizesafe keeps that finite
                        float3 w_spiky = PBF_Utils.SpikyKernelPow3(r) * math.normalizesafe(dir);
                        float corr = PBF_Utils.SmoothingKernelPoly6(r2) / W_dp;
                        float s_corr = -TensileK * corr * corr * corr * corr;
                        dp += (lambda + Lambda[j] + s_corr) * w_spiky;
                    }
                }

                dp /= PBF_Utils.TargetDensity;

                PsNew[i] = new Particle
                {
                    Position = position - dp,
                    ID = Id[i],
                };
            }
        }

        [BurstCompile]
        public struct UpdateJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<MyBoxCollider> Colliders;
            [ReadOnly] public NativeArray<float3> PosOld;
            [WriteOnly] public NativeArray<float3> Velocity;
            public NativeArray<Particle> Ps;

            public void Execute(int i)
            {
                Particle p = Ps[i];

                // float3 relativePos = p.Position - BoundsCenter;
                // float3 toBoundary = math.abs(relativePos);
                // float3 sign = math.sign(relativePos);
                // relativePos = math.select(relativePos, sign * BoundsExtent, toBoundary > BoundsExtent);
                // p.Position = relativePos + BoundsCenter;
                p.Position.y = math.max(1f, p.Position.y);
                for (int c = 0; c < Colliders.Length; c++)
                {
                    MyBoxCollider box = Colliders[c];
                    float3 dir = p.Position - box.Center;
                    float3 vec = math.abs(dir);
                    if (math.all(vec < box.Extent))
                    {
                        // push out along the axis with the least overlap (lowest axis wins ties)
                        float3 remain = box.Extent - vec;
                        bool pushX = remain.x <= remain.y && remain.x <= remain.z;
                        bool pushY = !pushX && remain.y <= remain.z;
                        bool3 pushAxis = new bool3(pushX, pushY, !pushX && !pushY);
                        p.Position = math.select(p.Position, box.Center + math.sign(dir) * box.Extent, pushAxis);
                    }
                }
                float3 vel = (p.Position - PosOld[i]) / PBF_Utils.DeltaTime;
                // NaN is sticky: a particle that goes non-finite stays non-finite and poisons every
                // neighbour loop it takes part in, which is how a single bad particle empties the
                // whole surface. Put it back where it was and drop its velocity instead.
                if (!math.all(math.isfinite(p.Position)) || !math.all(math.isfinite(vel)))
                {
                    float3 fallback = PosOld[i];
                    if (!math.all(math.isfinite(fallback)))
                        fallback = new float3(0f, 1f, 0f);
                    p.Position = fallback;
                    Velocity[i] = float3.zero;
                    Ps[i] = p;
                    return;
                }

                Velocity[i] = math.min(30, math.length(vel)) * math.normalizesafe(vel);
                Ps[i] = p;
            }
        }

        [BurstCompile]
        public struct ApplyViscosityJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> PosPredict;
            [ReadOnly] public NativeArray<float3> VelocityR;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: filled by CalcCellBoundsJob earlier in the same job chain
            [ReadOnly] public NativeArray<int3> CellBounds;
            [WriteOnly] public NativeArray<float3> VelocityW;
            public float ViscosityStrength;

            public void Execute(int i)
            {
                float3 pos = PosPredict[i];
                int3 coord = PBF_Utils.GetCoord(pos);
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                float3 viscosityForce = float3.zero;
                float3 vel = VelocityR[i];
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 range = PBF_Utils.GetCellRange(coord + math.int3(dx, dy, dz), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        if (i == j)
                            continue;

                        float3 dir = pos - PosPredict[j];
                        float r2 = math.lengthsq(dir);
                        if (r2 > PBF_Utils.h2) continue;

                        viscosityForce += (VelocityR[j] - vel) * PBF_Utils.SmoothingKernelPoly6(r2);
                    }
                }

                VelocityW[i] = vel + viscosityForce / PBF_Utils.TargetDensity * ViscosityStrength * PBF_Utils.DeltaTime;
            }
        }
    }
}