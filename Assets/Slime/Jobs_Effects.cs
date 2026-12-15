using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Slime
{
    public class Effects
    {
        public struct Component
        {
            public int ID;
            // Simulation units, absolute. Bounds are padded by the caller so they keep matching the
            // volume the density field used to report.
            public float3 Center;
            public float3 BoundsMin;
            public float3 BoundsMax;
            public int ParticleCount;

            public Component(int id)
            {
                ID = id;
                Center = float3.zero;
                BoundsMin = new float3(float.MaxValue, float.MaxValue, float.MaxValue);
                BoundsMax = new float3(float.MinValue, float.MinValue, float.MinValue);
                ParticleCount = 0;
            }
        }

        public struct Bubble
        {
            public float3 Pos;
            public float Radius;
            public float3 Vel;
            public float LifeTime;
        }

        /// <summary>
        /// Labels connected groups of particles with a union-find and writes the label into
        /// Particle.ID. Every particle is binned into its own cell (side h) and linked to the
        /// particles already found in that cell and in the three forward face neighbours, which
        /// covers every adjacent pair of occupied cells exactly once.
        ///
        /// Two particles therefore end up in the same component when they share a cell or sit in
        /// face-adjacent cells, i.e. up to about 2.45 units apart - the same reach the flood fill
        /// over the density field had (cells of 0.5 plus a 0.98 support), at a fraction of the cost.
        ///
        /// The binning is its own hash map keyed by the true cell coordinate. It used to read the
        /// solver's dense cell table, which is a fixed 64-cell window anchored at the lowest
        /// occupied cell: a single particle flung far away dragged that window off the slime, every
        /// link fell outside it, and the whole body shattered into one component per cell - and
        /// because components drive the controllers, it could never be gathered back together.
        ///
        /// This replaces that flood fill, so components no longer depend on the grid and the surface
        /// can be rebuilt on the GPU without reading anything back.
        /// </summary>
        [BurstCompile]
        public struct ConnectComponentParticleJob : IJob
        {
            // Written: every particle gets the id of its component, or -1 when it has no position.
            public NativeArray<Particle> Particles;
            // Scratch owned by the caller, one entry per particle.
            public NativeArray<int> Parent;
            public NativeArray<int> RootToId;
            // Scratch owned by the caller: true cell coord -> first particle seen in it.
            public NativeHashMap<int3, int> CellToParticle;

            public NativeList<Component> Components;

            // Grows the particle bounds to the volume the density field used to report, so the
            // controller radius derived from them keeps its old magnitude.
            public float BoundsPadding;

            public void Execute()
            {
                int count = Particles.Length;
                for (int i = 0; i < count; i++)
                {
                    Parent[i] = i;
                    RootToId[i] = -1;
                }
                CellToParticle.Clear();

                // Pass 1 bins every particle. Pass 2 links them, because a forward neighbour is
                // only in the map once pass 1 has seen it - linking while binning would connect a
                // cell only when its neighbour happened to be visited first, which is why a
                // compact blob used to come back as hundreds of separate components.
                for (int i = 0; i < count; i++)
                {
                    float3 pos = Particles[i].Position;
                    if (!math.all(math.isfinite(pos))) continue;

                    int3 coord = PBF_Utils.GetCoord(pos);
                    if (CellToParticle.TryGetValue(coord, out int first))
                        Union(i, first);
                    else
                        CellToParticle.TryAdd(coord, i);
                }

                for (int i = 0; i < count; i++)
                {
                    float3 pos = Particles[i].Position;
                    if (!math.all(math.isfinite(pos))) continue;

                    // Forward face neighbours only: a diagonal gap must not glue two blobs together.
                    int3 coord = PBF_Utils.GetCoord(pos);
                    Link(i, coord + new int3(1, 0, 0));
                    Link(i, coord + new int3(0, 1, 0));
                    Link(i, coord + new int3(0, 0, 1));
                }

                for (int i = 0; i < count; i++)
                {
                    Particle p = Particles[i];
                    if (!math.all(math.isfinite(p.Position)))
                    {
                        p.ID = -1;
                        Particles[i] = p;
                        continue;
                    }

                    int root = Find(i);
                    int id = RootToId[root];
                    if (id < 0)
                    {
                        id = Components.Length;
                        RootToId[root] = id;
                        Components.Add(new Component(id));
                    }

                    Component c = Components[id];
                    c.ParticleCount++;
                    c.BoundsMin = math.min(c.BoundsMin, p.Position);
                    c.BoundsMax = math.max(c.BoundsMax, p.Position);
                    Components[id] = c;

                    p.ID = id;
                    Particles[i] = p;
                }

                float3 pad = new float3(BoundsPadding, BoundsPadding, BoundsPadding);
                for (int i = 0; i < Components.Length; i++)
                {
                    Component c = Components[i];
                    c.BoundsMin -= pad;
                    c.BoundsMax += pad;
                    c.Center = (c.BoundsMin + c.BoundsMax) * 0.5f;
                    Components[i] = c;
                }
            }

            /// <summary>
            /// Unions particle a with the first particle found in an occupied neighbour cell.
            /// </summary>
            private void Link(int a, int3 cell)
            {
                if (CellToParticle.TryGetValue(cell, out int b))
                    Union(a, b);
            }

            private int Find(int i)
            {
                int root = i;
                while (Parent[root] != root)
                    root = Parent[root];
                // Path compression, so later lookups stay flat.
                while (Parent[i] != root)
                {
                    int next = Parent[i];
                    Parent[i] = root;
                    i = next;
                }
                return root;
            }

            private void Union(int a, int b)
            {
                int ra = Find(a);
                int rb = Find(b);
                if (ra == rb) return;
                // Lowest index wins, so the label order follows the (cell sorted) particle order
                // instead of the hash bucket order the block flood fill used.
                if (ra < rb) Parent[rb] = ra;
                else Parent[ra] = rb;
            }
        }

        [BurstCompile]
        public struct RayInsectJob : IJob
        {
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<float> Grid;
            public NativeArray<float3> Result;
            public float Threshold;
            public float3 Pos;
            public float3 Dir;
            public float3 MinPos;
            
            public void Execute()
            {
                float3 cur = Pos;
                float oldValue = 0;
                int3 oldCoord = int3.zero;
                for (int i = 0; i < 20; i++)
                {
                    int3 coord = (int3)math.floor((cur - MinPos) / PBF_Utils.CellSize);
                    if (math.all(coord == oldCoord)) continue;
                    oldCoord = coord;
                    int3 key = coord >> 2;
                    if (GridLut.ContainsKey(key))
                    {
                        int offset = GridLut[key];
                        float curValue = Grid[offset + GetLocalIndex(coord & 3)];
                        if (curValue < Threshold)
                        {
                            cur = math.lerp(cur - Dir * 0.5f, cur, (Threshold - oldValue) / (curValue - oldValue));
                            break;
                        }
                        oldValue = curValue;
                    }
                    else
                        break;
                    
                    cur += Dir * 0.5f;
                }
                Result[0] = cur;
            }

            private int GetLocalIndex(int3 coord)
            {
                return coord.x + 4 * (coord.y + 4 * coord.z);
            }
        }

        [BurstCompile]
        public struct GenerateBubblesJobs : IJob
        {
            [ReadOnly] public NativeArray<int4> Keys;
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<float> Grid;

            [WriteOnly] public NativeArray<Bubble> BubblesBuffer;
            public NativeList<int> BubblesStack;
            public float Threshold;
            public float Speed;
            public int BlockCount;
            public float3 MinPos;
            public uint Seed;
            
            public void Execute()
            {
                var rnd = new Random(Seed);
                for (int i = 0; i < BlockCount; i++)
                {
                    int3 key = Keys[i].xyz;
                    int offset = GridLut[key];
                    for (int j = 0; j < 64; j++)
                    {
                        float data = Grid[offset + j];
                        if (data < Threshold) continue;

                        if (BubblesStack.Length < 1) 
                            return;
                        
                        var coord = key * 4 + GetLocalCoord(j);
                        
                        if (coord.y > 2 || rnd.NextFloat() > Speed) continue;
                        
                        int id = BubblesStack[0];
                        BubblesStack.RemoveAtSwapBack(0);
                        float radius = (rnd.NextFloat() * 0.7f + 0.3f) * PBF_Utils.CellSize;
                        Bubble bubble = new Bubble()
                        {
                            Pos = MinPos + PBF_Utils.CellSize * (coord + new float3(rnd.NextFloat(), rnd.NextFloat() - 1, rnd.NextFloat())),
                            Radius = radius,
                            Vel = new float3(0, radius * 2, 0),
                            LifeTime = 1,
                        };
                        
                        BubblesBuffer[id] = bubble;
                    }
                }
            }
            private int3 GetLocalCoord(int i)
            {
                return new int3(i & 3, (i >> 2) & 3, (i >> 4) & 3);
            }
        }

        [BurstCompile]
        public struct BubblesViscosityJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<Particle> Particles;
            [ReadOnly] public NativeArray<float3> VelocityR;
            [ReadOnly] public NativeArray<int2> CellTable;
            // read inside Execute: the last Simulate() call has completed the job that fills this
            [ReadOnly] public NativeArray<int3> CellBounds;
            [ReadOnly] public NativeList<ParticleController> Controllers;
            public NativeArray<Bubble> BubblesBuffer;
            public float ViscosityStrength;

            public void Execute(int i)
            {
                Bubble bubble = BubblesBuffer[i];
                if (bubble.LifeTime < 0) 
                    return;
                
                float3 vel = bubble.Vel;
                float3 pos = bubble.Pos;

                // for (int j = 0; j < Controllers.Length; j++)
                // {
                //     ParticleController cl = Controllers[j];
                //     float3 toCenter = cl.Center + new float3(0, cl.Radius * 0.05f, 0) - pos;
                //     float len = math.length(toCenter);
                //     if (len < cl.Radius)
                //     {
                //         vel += cl.Velocity * (cl.Concentration * 0.1f * PBF_Utils.DeltaTime);
                //         // vel += 0.5f * cl.Concentration * PBF_Utils.DeltaTime * math.min(1, len * 0.1f) * math.normalizesafe(toCenter);
                //     }
                // }
                
                int3 coord = PBF_Utils.GetCoord(pos);
                int3 cellMin = CellBounds[0];
                int3 cellDims = CellBounds[1];
                float3 viscosityVel = float3.zero;
                float rho = 0;
                for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 range = PBF_Utils.GetCellRange(coord + math.int3(dx, dy, dz), cellMin, cellDims, CellTable);
                    for (int j = range.x; j < range.y; j++)
                    {
                        float3 dir = pos - Particles[j].Position;
                        float r2 = math.lengthsq(dir);
                        if (r2 > PBF_Utils.h2) continue;

                        float weight =  PBF_Utils.SmoothingKernelPoly6(r2);
                        viscosityVel += VelocityR[j] * weight;
                        rho += weight;
                    }
                }

                viscosityVel = rho > 1e-5f ? viscosityVel / rho : float3.zero;

                float y = math.min(4, pos.y) * 0.25f;
                bubble.Vel = math.lerp(vel, viscosityVel, new float3(y, ViscosityStrength, y));
                
                BubblesBuffer[i] = bubble;
            }
        }

        [BurstCompile]
        public struct UpdateBubblesJob : IJob
        {
            [ReadOnly] public NativeHashMap<int3, int> GridLut;
            [ReadOnly] public NativeArray<float> Grid;

            public NativeArray<Bubble> BubblesBuffer;
            public NativeList<int> BubblesStack;
            
            public float3 MinPos;
            public float Threshold;
            
            public void Execute()
            {
                for (int i = 0; i < BubblesBuffer.Length; i++)
                {
                    Bubble b = BubblesBuffer[i];
                    if (b.LifeTime < 0)
                        continue;
                    b.Vel.y += b.Radius * b.Radius * PBF_Utils.DeltaTime * 10;
                    b.Pos += b.Vel * PBF_Utils.DeltaTime * 2;
                    b.LifeTime += PBF_Utils.DeltaTime;
                    float scale = 1.002f;
                    b.Radius *= scale;

                    int3 coord = (int3)math.floor((b.Pos - MinPos) / PBF_Utils.CellSize);
                    int3 key = coord >> 2;
                    if (!GridLut.ContainsKey(key))
                    {
                        b.LifeTime = -1;
                        b.Radius = 0;
                        BubblesStack.Add(i);
                    }
                    else
                    {
                        int offset = GridLut[key];
                        float data = Grid[offset + GetLocalIndex(coord & 3)];
                        if (data < Threshold)
                        {
                            b.LifeTime = -1;
                            b.Radius = 0;
                            BubblesStack.Add(i);
                        }
                    }

                    BubblesBuffer[i] = b;
                }
            }
            
            private int GetLocalIndex(int3 coord)
            {
                return coord.x + 4 * (coord.y + 4 * coord.z);
            }
        }
    }
}
