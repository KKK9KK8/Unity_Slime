using System.Collections.Generic;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Profiling;
using Probe = Slime.RuntimePerfProbe;

namespace Slime
{
    public class Slime_PBF : MonoBehaviour
    {
        [System.Serializable]
        public enum RenderMode
        {
            Particles,
            Surface,
        }
        
        private struct SlimeInstance
        {
            public bool Active;
            public float3 Center;
            public Vector3 Pos;
            public Vector3 Dir;
            public float Radius;
            public int ControllerID;
        }
        

        [SerializeField, Range(0, 1)] private float bubbleSpeed = 0.2f;
        [SerializeField, Range(0, 100)] private float viscosityStrength = 1.0f;
        [SerializeField, Range(0.1f, 100)] private float concentration = 10f;
        [SerializeField, Range(-10, 10)] private float gravity = -5f;
        [SerializeField, Range(0, 5)] private float threshold = 1f;
        [SerializeField] private bool useAnisotropic = true;

        [Tooltip("Radius of the droplet drawn around a particle with no neighbours, in simulation units " +
                 "(rest particle spacing is about 0.76). Shrinks with each neighbour; needs at least two.")]
        [SerializeField, Range(0.25f, 0.9f)] private float dropletRadius = 0.6f;

        [Tooltip("How many FixedUpdate ticks between two connected-component passes. 1 = every tick.")]
        [SerializeField, Min(1)] private int ccaInterval = 1;
        private int _ccaTick;

        [Tooltip("Grows the component bounds so the controller radius keeps the magnitude it had when " +
                 "components were measured on the density field. 0.55 reproduces the old radius on a " +
                 "resting blob; 0 = use the raw particle bounds.")]
        [SerializeField, Range(0f, 2f)] private float ccaBoundsPadding = 0.55f;

        [Tooltip("Solver substeps per FixedUpdate tick. 2 is the tuned default; 1 halves the solver " +
                 "cost but makes the slime softer and more compressible.")]
        [SerializeField, Range(1, 4)] private int substeps = 2;

        [Tooltip("How many FixedUpdate ticks between two surface rebuilds. 1 = every tick. The mesh, " +
                 "density field, components and bubbles all keep their previous state in between, " +
                 "so the slime only looks lower-frequency, never wrong.")]
        [SerializeField, Min(1)] private int surfaceInterval = 1;
        private int _surfaceTick;
        
        [SerializeField] private Mesh faceMesh;
        [SerializeField] private Material faceMat;
        [SerializeField] private Material mat;
        [SerializeField] private Mesh particleMesh;
        [SerializeField] private Material particleMat;
        [SerializeField] private Material bubblesMat;
        
        public Transform trans;
        public RenderMode renderMode = RenderMode.Surface;
        public int blockNum;
        public int bubblesNum;
        public float3 minPos;
        public float3 maxPos;

        public bool gridDebug;
        public bool componentDebug;

        #region Buffers
        
        private NativeArray<Particle> _particles;
        private NativeArray<Particle> _particlesTemp;
        private NativeArray<float3> _posPredict;
        private NativeArray<float3> _posOld;
        private NativeArray<float> _lambdaBuffer;
        private NativeArray<float3> _velocityBuffer;
        private NativeArray<float3> _velocityTempBuffer;
        private NativeArray<int2> _cellTable;
        private NativeArray<int3> _cellBounds;
        private NativeArray<int2> _hashes;
        private NativeArray<float4x4> _covBuffer;
        private NativeArray<float> _dropletRadiusBuffer;
        private NativeHashSet<int3> _dropletSeen;
        private NativeList<int3> _dropletKeys;
        private NativeArray<MyBoxCollider> _colliderBuffer;
        
        private NativeArray<float3> _boundsBuffer;
        private int _gridCapacity;
        private NativeArray<float> _gridBuffer;
        private NativeArray<float> _gridTempBuffer;
        private NativeHashMap<int3, int> _gridLut;
        private NativeArray<int4> _blockBuffer;
        private NativeArray<int> _blockColorBuffer;
        
        private NativeArray<Effects.Bubble> _bubblesBuffer;
        private NativeList<int> _bubblesPoolBuffer;
        
        private NativeList<Effects.Component> _componentsBuffer;
        // Union-find scratch for the particle level connected components, one entry per particle.
        private NativeArray<int> _ccaParent;
        private NativeArray<int> _ccaRootToId;
        private NativeList<ParticleController> _controllerBuffer;
        private NativeList<ParticleController> _lastControllerBuffer;
        
        private ComputeBuffer _particlePosBuffer;
        private ComputeBuffer _particleCovBuffer;
        private ComputeBuffer _bubblesDataBuffer;
        
        #endregion
        
        private float3 _lastMousePos;
        private bool _mouseDown;
        private float3 _velocityY = float3.zero;
        private Bounds _bounds;
        private Vector3 _velocity = Vector3.zero;

        private LMarchingCubes _marchingCubes;
        private Mesh _mesh;
        
        private int batchCount = 64;
        private bool _connect;
        private NativeList<SlimeInstance> _slimeInstances;
        private int _controlledInstance;
        private Stack<int> _instancePool;

        void Awake()
        {
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 60;
        }

        void Start()
        {
            _particles = new NativeArray<Particle>(PBF_Utils.Num, Allocator.Persistent);
            float half = PBF_Utils.Width / 2.0f;
            for (int i = 0; i < PBF_Utils.Width / 2; i++)
            for (int j = 0; j < PBF_Utils.Width; j++)
            for (int k = 0; k < PBF_Utils.Width; k++)
            {
                var idx = i * PBF_Utils.Width * PBF_Utils.Width + j * PBF_Utils.Width + k;
                _particles[idx] = new Particle
                {
                    Position = new float3(k - half, j, i - half) * 0.5f,
                    ID = 0,
                };
            }

            int particleNum = PBF_Utils.Num;
            _particlesTemp = new NativeArray<Particle>(particleNum, Allocator.Persistent);
            _posPredict = new NativeArray<float3>(particleNum, Allocator.Persistent);
            _posOld = new NativeArray<float3>(particleNum, Allocator.Persistent);
            _lambdaBuffer = new NativeArray<float>(particleNum, Allocator.Persistent);
            _velocityBuffer = new NativeArray<float3>(particleNum, Allocator.Persistent);
            _velocityTempBuffer = new NativeArray<float3>(particleNum, Allocator.Persistent);
            _boundsBuffer = new NativeArray<float3>(2, Allocator.Persistent);
            // Blocks are discovered at runtime and can exceed GridNum (spread-out or split slime),
            // so the dense buffers grow on demand; GridNum is only the starting size.
            _gridCapacity = PBF_Utils.GridNum;
            int gridCells = PBF_Utils.GridSize * _gridCapacity;
            _gridBuffer = new NativeArray<float>(gridCells, Allocator.Persistent);
            _gridTempBuffer = new NativeArray<float>(gridCells, Allocator.Persistent);
            _gridLut = new NativeHashMap<int3, int>(PBF_Utils.GridNum, Allocator.Persistent);
            _covBuffer = new NativeArray<float4x4>(particleNum, Allocator.Persistent);
            _dropletRadiusBuffer = new NativeArray<float>(particleNum, Allocator.Persistent);
            _dropletSeen = new NativeHashSet<int3>(64, Allocator.Persistent);
            _dropletKeys = new NativeList<int3>(64, Allocator.Persistent);
            _blockBuffer = new NativeArray<int4>(_gridCapacity, Allocator.Persistent);
            _blockColorBuffer = new NativeArray<int>(9, Allocator.Persistent);
            
            _bubblesBuffer  = new NativeArray<Effects.Bubble>(PBF_Utils.BubblesCount, Allocator.Persistent);
            _bubblesPoolBuffer = new NativeList<int>(PBF_Utils.BubblesCount, Allocator.Persistent);
            for (int i = 0; i < PBF_Utils.BubblesCount; ++i)
            {
                _bubblesBuffer[i] = new Effects.Bubble()
                {
                    LifeTime = -1,
                };
                _bubblesPoolBuffer.Add(i);
            }

            _cellTable = new NativeArray<int2>(
                PBF_Utils.CellTableCap * PBF_Utils.CellTableCap * PBF_Utils.CellTableCap, Allocator.Persistent);
            _cellBounds = new NativeArray<int3>(2, Allocator.Persistent);
            _hashes = new NativeArray<int2>(particleNum, Allocator.Persistent);
            
            _componentsBuffer = new NativeList<Effects.Component>(16, Allocator.Persistent);
            _ccaParent = new NativeArray<int>(particleNum, Allocator.Persistent);
            _ccaRootToId = new NativeArray<int>(particleNum, Allocator.Persistent);
            _controllerBuffer = new NativeList<ParticleController>(16, Allocator.Persistent);
            _controllerBuffer.Add(new ParticleController
            {
                Center = float3.zero,
                Radius = PBF_Utils.InvScale,
                Velocity = float3.zero,
                Concentration = concentration,
            });
            _lastControllerBuffer = new NativeList<ParticleController>(16, Allocator.Persistent);

            _marchingCubes = new LMarchingCubes();

            _particlePosBuffer = new ComputeBuffer(particleNum, sizeof(float) * 4);
            _particleCovBuffer = new ComputeBuffer(particleNum, sizeof(float) * 16);
            _bubblesDataBuffer  = new ComputeBuffer(PBF_Utils.BubblesCount, sizeof(float) * 8);
            particleMat.SetBuffer("_ParticleBuffer", _particlePosBuffer);
            particleMat.SetBuffer("_CovarianceBuffer", _particleCovBuffer);
            bubblesMat.SetBuffer("_BubblesBuffer", _bubblesDataBuffer);

            _slimeInstances = new NativeList<SlimeInstance>(16,  Allocator.Persistent);
            _slimeInstances.Add(new SlimeInstance()
            {
                Center = Vector3.zero,
                Pos = Vector3.zero,
                Dir = Vector3.right,
                Radius = 1
            });
            _instancePool = new Stack<int>();
            var colliders = GetComponentsInChildren<BoxCollider>();
            _colliderBuffer = new NativeArray<MyBoxCollider>(colliders.Length, Allocator.Persistent);
            for (int i = 0; i < colliders.Length; ++i)
            {
                _colliderBuffer[i] = new MyBoxCollider()
                {
                    Center = colliders[i].bounds.center * PBF_Utils.InvScale,
                    Extent = colliders[i].bounds.extents * PBF_Utils.InvScale + Vector3.one,
                };
            }
        }

        private void OnDestroy()
        {
            if (_particles.IsCreated) _particles.Dispose();
            if (_particlesTemp.IsCreated) _particlesTemp.Dispose();
            if (_cellTable.IsCreated) _cellTable.Dispose();
            if (_cellBounds.IsCreated) _cellBounds.Dispose();
            if (_hashes.IsCreated) _hashes.Dispose();
            if (_posPredict.IsCreated) _posPredict.Dispose();
            if (_posOld.IsCreated) _posOld.Dispose();
            if (_lambdaBuffer.IsCreated) _lambdaBuffer.Dispose();
            if (_velocityBuffer.IsCreated) _velocityBuffer.Dispose();
            if (_velocityTempBuffer.IsCreated) _velocityTempBuffer.Dispose();
            if (_boundsBuffer.IsCreated) _boundsBuffer.Dispose();
            if (_gridBuffer.IsCreated) _gridBuffer.Dispose();
            if (_gridTempBuffer.IsCreated) _gridTempBuffer.Dispose();
            if (_covBuffer.IsCreated) _covBuffer.Dispose();
            if (_dropletRadiusBuffer.IsCreated) _dropletRadiusBuffer.Dispose();
            if (_dropletSeen.IsCreated) _dropletSeen.Dispose();
            if (_dropletKeys.IsCreated) _dropletKeys.Dispose();
            if (_gridLut.IsCreated) _gridLut.Dispose();
            if (_blockBuffer.IsCreated) _blockBuffer.Dispose();
            if (_blockColorBuffer.IsCreated) _blockColorBuffer.Dispose();
            if (_bubblesBuffer.IsCreated) _bubblesBuffer.Dispose();
            if (_bubblesPoolBuffer.IsCreated) _bubblesPoolBuffer.Dispose();
            if (_componentsBuffer.IsCreated) _componentsBuffer.Dispose();
            if (_ccaParent.IsCreated) _ccaParent.Dispose();
            if (_ccaRootToId.IsCreated) _ccaRootToId.Dispose();
            if (_controllerBuffer.IsCreated) _controllerBuffer.Dispose();
            if (_lastControllerBuffer.IsCreated) _lastControllerBuffer.Dispose();
            if (_slimeInstances.IsCreated) _slimeInstances.Dispose();
            if (_colliderBuffer.IsCreated)  _colliderBuffer.Dispose();

            _marchingCubes.Dispose();
            _particlePosBuffer.Release();
            _particleCovBuffer.Release();
            _bubblesDataBuffer.Release();

        }

        void Update()
        {
            HandleMouseInteraction();

            if (renderMode == RenderMode.Particles)
            {
                Graphics.DrawMeshInstancedProcedural(particleMesh, 0, particleMat, _bounds, PBF_Utils.Num);
            }
            else if (renderMode == RenderMode.Surface)
            {
                if (_mesh != null)
                    Graphics.DrawMesh(_mesh, Matrix4x4.TRS(_bounds.min, Quaternion.identity, Vector3.one), mat, 0);

                Graphics.DrawMeshInstancedProcedural(particleMesh, 0, bubblesMat, _bounds, PBF_Utils.BubblesCount);
            }

            if (concentration > 5)
            {
                foreach (var slime in _slimeInstances)
                {
                    if (!slime.Active) continue;

                    Graphics.DrawMesh(faceMesh, Matrix4x4.TRS(slime.Pos * PBF_Utils.Scale,
                        Quaternion.LookRotation(-slime.Dir),
                        0.2f * math.sqrt(slime.Radius * PBF_Utils.Scale) * Vector3.one), faceMat, 0);
                }
            }
        }

        private void FixedUpdate()
        {
            Probe.BeginFixedStep();
            Probe.Begin(PerfStage.FixedTotal);

            for (int i = 0; i < substeps; i++)
            {
                Profiler.BeginSample("Simulate");
                Probe.Begin(PerfStage.Simulate);
                Simulate();
                Probe.End(PerfStage.Simulate);
                Profiler.EndSample();
            }

            _surfaceTick++;
            if (surfaceInterval <= 1 || _surfaceTick % surfaceInterval == 0)
                Surface();
            
            Probe.Begin(PerfStage.Control);
            Control();
            Probe.End(PerfStage.Control);
            
            Probe.Begin(PerfStage.Bubbles);
            Bubbles();
            Probe.End(PerfStage.Bubbles);
            
            bubblesNum = PBF_Utils.BubblesCount - _bubblesPoolBuffer.Length;
            
            if (renderMode == RenderMode.Particles)
            {
                _particlePosBuffer.SetData(_particles);
                particleMat.SetInt("_Aniso", 0);
            }
            else
                _bubblesDataBuffer.SetData(_bubblesBuffer);
            
            _bounds = new Bounds()
            {
                min = minPos * PBF_Utils.Scale,
                max = maxPos * PBF_Utils.Scale
            };

            Probe.End(PerfStage.FixedTotal);
        }

        private void Surface()
        {
            Probe.Begin(PerfStage.SurfaceTotal);

            Profiler.BeginSample("Render");
            Probe.Begin(PerfStage.Render);

            var handle = new Reconstruction.ComputeMeanPosJob
            {
                Ps = _particles,
                MeanPos = _particlesTemp,
                GMatrix = _covBuffer,
                DropletRadius = _dropletRadiusBuffer,
                IsolatedDropletRadius = dropletRadius,
                ComputeCovariance = useAnisotropic,
                CellTable = _cellTable,
                CellBounds = _cellBounds,
            }.Schedule(_particles.Length, batchCount);

            if (useAnisotropic)
            {
                handle = new Reconstruction.ComputeCovarianceJob
                {
                    GMatrix = _covBuffer,
                }.Schedule(_particles.Length, batchCount, handle);
            }

            new Reconstruction.CalcBoundsJob()
            {
                Ps = _particles,
                Bounds = _boundsBuffer,
            }.Schedule(handle).Complete();

            Profiler.EndSample();
            Probe.End(PerfStage.Render);

            _gridLut.Clear();
            float blockSize = PBF_Utils.CellSize * 4;
            minPos = math.floor(_boundsBuffer[0] / blockSize) * blockSize;
            maxPos = math.ceil(_boundsBuffer[1] / blockSize) * blockSize;

            Profiler.BeginSample("Allocate");
            Probe.Begin(PerfStage.Allocate);

            // Discover the blocks first; the dense buffers are sized to fit them afterwards.
            new Reconstruction.AllocateBlockJob()
            {
                Ps = _particlesTemp,
                GridLut = _gridLut,
                MinPos = minPos,
            }.Schedule().Complete();

            var keys = _gridLut.GetKeyArray(Allocator.TempJob);
            blockNum = keys.Length;

            EnsureGridCapacity(blockNum);

            new Reconstruction.ClearGridJob
            {
                Grid = _gridBuffer,
            }.Schedule(blockNum, batchCount).Complete();

            new Reconstruction.ColorBlockJob()
            {
                Keys = keys,
                Blocks = _blockBuffer,
                BlockColors = _blockColorBuffer,
            }.Schedule().Complete();

            Profiler.EndSample();
            Probe.End(PerfStage.Allocate);

            Profiler.BeginSample("Splat");
            Probe.Begin(PerfStage.Splat);

#if USE_SPLAT_SINGLE_THREAD
            handle = new Reconstruction.DensityProjectionJob()
            {
                Ps = _particlesTemp,
                GMatrix = _covBuffer,
                Grid = _gridBuffer,
                GridLut = _gridLut,
                MinPos = minPos,
                UseAnisotropic = useAnisotropic,
            }.Schedule();
#elif USE_SPLAT_COLOR8
            for (int i = 0; i < 8; i++)
            {
                int2 slice = new int2(_blockColorBuffer[i], _blockColorBuffer[i + 1]);
                int count = slice.y - slice.x;
                handle = new Reconstruction.DensitySplatColoredJob()
                {
                    ColorKeys = _blockBuffer.Slice(slice.x, count),
                    Ps = _particlesTemp,
                    GMatrix = _covBuffer,
                    Grid = _gridBuffer,
                    GridLut = _gridLut,
                    CellTable = _cellTable,
                    CellBounds = _cellBounds,
                    MinPos = minPos,
                    UseAnisotropic = useAnisotropic,
                }.Schedule(count, count, handle);
            }
#else
            handle = new Reconstruction.DensityProjectionParallelJob()
            {
                Ps = _particlesTemp,
                GMatrix = _covBuffer,
                GridLut = _gridLut,
                Grid = _gridBuffer,
                CellTable = _cellTable,
                CellBounds = _cellBounds,
                Keys = keys,
                UseAnisotropic = useAnisotropic,
                MinPos = minPos,
            }.Schedule(keys.Length, batchCount);
#endif
            handle.Complete();
            Profiler.EndSample();
            Probe.End(PerfStage.Splat);

            Profiler.BeginSample("Blur");
            Probe.Begin(PerfStage.Blur);

            new Reconstruction.GridBlurJob()
            {
                Keys = keys,
                GridLut = _gridLut,
                GridRead = _gridBuffer,
                GridWrite = _gridTempBuffer,
            }.Schedule(keys.Length, batchCount, handle).Complete();

            // Fragments of one or two particles never reach the threshold; give them a droplet.
            // Only the blocks that actually hold such a particle are visited.
            new Reconstruction.CollectDropletBlocksJob
            {
                Ps = _particlesTemp,
                DropletRadius = _dropletRadiusBuffer,
                GridLut = _gridLut,
                Seen = _dropletSeen,
                DropletKeys = _dropletKeys,
                MinPos = minPos,
            }.Schedule().Complete();

            if (_dropletKeys.Length > 0)
            {
                new Reconstruction.DropletJob
                {
                    Ps = _particlesTemp,
                    DropletRadius = _dropletRadiusBuffer,
                    GridLut = _gridLut,
                    CellTable = _cellTable,
                    CellBounds = _cellBounds,
                    Keys = _dropletKeys.AsArray(),
                    BlurredGrid = _gridTempBuffer,
                    Threshold = threshold,
                    MinPos = minPos,
                }.Schedule(_dropletKeys.Length, batchCount).Complete();
            }

            Profiler.EndSample();
            Probe.End(PerfStage.Blur);

            Profiler.BeginSample("Marching cubes");
            Probe.Begin(PerfStage.MarchingCubes);
            _mesh = _marchingCubes.MarchingCubesParallel(keys, _gridLut, _gridTempBuffer, threshold, PBF_Utils.Scale * PBF_Utils.CellSize);
            Profiler.EndSample();
            Probe.End(PerfStage.MarchingCubes);
            
            Profiler.BeginSample("CCA");
            Probe.Begin(PerfStage.Cca);
            _ccaTick++;
            if (ccaInterval <= 1 || _ccaTick % ccaInterval == 0)
            {
                _componentsBuffer.Clear();
                new Effects.ConnectComponentParticleJob
                {
                    Particles = _particles,
                    Hashes = _hashes,
                    PosPredict = _posPredict,
                    CellTable = _cellTable,
                    CellBounds = _cellBounds,
                    Parent = _ccaParent,
                    RootToId = _ccaRootToId,
                    Components = _componentsBuffer,
                    BoundsPadding = ccaBoundsPadding,
                }.Schedule().Complete();
            }

            Profiler.EndSample();
            Probe.End(PerfStage.Cca);

            keys.Dispose();

            Probe.End(PerfStage.SurfaceTotal);
        }

        /// <summary>
        /// AllocateBlockJob hands out contiguous offsets (0 .. blockCount-1) * GridSize, and nothing
        /// stops the block count at GridNum once the slime spreads out or splits. Every dense buffer is
        /// therefore grown to hold all allocated blocks before anything indexes it.
        /// </summary>
        private void EnsureGridCapacity(int blockCount)
        {
            if (blockCount <= _gridCapacity) return;

            int oldCapacity = _gridCapacity;
            int capacity = _gridCapacity;
            while (capacity < blockCount) capacity *= 2;

            _gridBuffer.Dispose();
            _gridTempBuffer.Dispose();
            _blockBuffer.Dispose();

            _gridCapacity = capacity;
            int gridCells = PBF_Utils.GridSize * capacity;
            _gridBuffer = new NativeArray<float>(gridCells, Allocator.Persistent);
            _gridTempBuffer = new NativeArray<float>(gridCells, Allocator.Persistent);
            _blockBuffer = new NativeArray<int4>(capacity, Allocator.Persistent);

            Debug.LogWarning($"[Slime] surface grid grew {oldCapacity} -> {capacity} blocks ({blockCount} needed). " +
                             "Surface cost scales with the block count.", this);
        }

        private void Simulate()
        {
            // one dependency chain, synced once at the end
            var handle = new Simulation_PBF.ApplyForceJob
            {
                Ps = _particles,
                Velocity = _velocityBuffer,
                PsNew = _particlesTemp,
                Controllers = _controllerBuffer,
                Gravity = new float3(0, gravity, 0),
            }.Schedule(_particles.Length, batchCount);

            handle = new Simulation_PBF.CalcCellBoundsJob
            {
                Ps = _particlesTemp,
                CellBounds = _cellBounds,
            }.Schedule(handle);

            handle = new Simulation_PBF.HashJob
            {
                Ps = _particlesTemp,
                Hashes = _hashes,
            }.Schedule(_particles.Length, batchCount, handle);

            handle = _hashes.SortJob(new PBF_Utils.Int2Comparer()).Schedule(handle);

            handle = new Simulation_PBF.BuildCellTableJob
            {
                Hashes = _hashes,
                Ps = _particlesTemp,
                CellBounds = _cellBounds,
                CellTable = _cellTable,
            }.Schedule(handle);

            handle = new Simulation_PBF.ShuffleJob
            {
                Hashes = _hashes,
                PsRaw = _particles,
                PsNew = _particlesTemp,
                Velocity = _velocityBuffer,
                PosOld = _posOld,
                PosPredict = _posPredict,
                VelocityOut = _velocityTempBuffer,
            }.Schedule(_particles.Length, batchCount, handle);

            handle = new Simulation_PBF.ComputeLambdaJob
            {
                CellTable = _cellTable,
                CellBounds = _cellBounds,
                PosPredict = _posPredict,
                Lambda = _lambdaBuffer,
            }.Schedule(_particles.Length, batchCount, handle);

            handle = new Simulation_PBF.ComputeDeltaPosJob
            {
                CellTable = _cellTable,
                CellBounds = _cellBounds,
                PosPredict = _posPredict,
                Lambda = _lambdaBuffer,
                PsNew = _particles,
            }.Schedule(_particles.Length, batchCount, handle);

            handle = new Simulation_PBF.UpdateJob
            {
                Ps = _particles,
                PosOld = _posOld,
                Colliders = _colliderBuffer,
                Velocity = _velocityTempBuffer,
            }.Schedule(_particles.Length, batchCount, handle);

            handle = new Simulation_PBF.ApplyViscosityJob
            {
                CellTable = _cellTable,
                CellBounds = _cellBounds,
                PosPredict = _posPredict,
                VelocityR = _velocityTempBuffer,
                VelocityW = _velocityBuffer,
                ViscosityStrength = viscosityStrength,
            }.Schedule(_particles.Length, batchCount, handle);

            handle.Complete();
        }

        private void Control()
        {
            _controllerBuffer.Clear();

            for (int i = 0; i < _componentsBuffer.Length; i++)
            {
                var component = _componentsBuffer[i];
                // Half extent in simulation units; components are measured on particles now.
                float3 extent = component.BoundsMax - component.Center;
                // float radius = math.max(extent.x , math.max(extent.y, extent.z)) * 1.5f;
                float radius = math.max(1, (extent.x + extent.y + extent.z) * 0.6f);
                float3 center = component.Center;
                if (extent.y < 3 * PBF_Utils.CellSize)
                    center.y += extent.y * PBF_Utils.Scale;
                float3 toMain = 5 * math.normalizesafe((float3)trans.position * PBF_Utils.InvScale - center);
                _controllerBuffer.Add(new ParticleController()
                {
                    Center = center,
                    Radius = radius,
                    Velocity = _connect ? toMain : float3.zero,
                    Concentration = concentration,
                });
            }
            if (_controllerBuffer.Length == 1) _connect = false;
            
            RearrangeInstances();
        }

        private void RearrangeInstances()
        {
            if (_slimeInstances.Length - _instancePool.Count > _controllerBuffer.Length)
            {
                var used = new NativeArray<bool>(_slimeInstances.Length, Allocator.Temp);
                for (int controllerID = 0; controllerID < _controllerBuffer.Length; controllerID++)
                {
                    var controller = _controllerBuffer[controllerID];
                    var center = controller.Center;
                    int instanceID = -1;
                    float minDst = float.MaxValue;
                    for (int j = 0; j < _slimeInstances.Length; j++)
                    {
                        var slime = _slimeInstances[j];
                        if (used[j] || !slime.Active) continue;
                        var pos = slime.Center;
                        float dst = math.lengthsq(center - pos);
                        if (dst < minDst)
                        {
                            minDst = dst;
                            instanceID = j;
                        }
                    }
                    
                    used[instanceID] = true;
                    UpdateInstanceController(instanceID, controllerID);
                }

                for (int i = 0; i < _slimeInstances.Length; i++)
                {
                    var slime = _slimeInstances[i];
                    if (used[i] || !slime.Active) continue;
                    slime.Active = false;
                    _slimeInstances[i] = slime;
                    _instancePool.Push(i);
                }
                used.Dispose();

                if (!_slimeInstances[_controlledInstance].Active)
                {
                    float3 pos = trans.position * PBF_Utils.InvScale;
                    float minDst = float.MaxValue;
                    for (int i = 0; i < _slimeInstances.Length; i++)
                    {
                        var slime = _slimeInstances[i];
                        if (!slime.Active) continue;

                        float dst = math.lengthsq(pos - slime.Center);
                        if (dst < minDst)
                        {
                            minDst = dst;
                            _controlledInstance = i;
                        }
                    }

                    int controllerID = _slimeInstances[_controlledInstance].ControllerID;
                    UpdateInstanceController(_controlledInstance, controllerID);
                }
            }
            else
            {
                var used = new NativeArray<bool>(_controllerBuffer.Length, Allocator.Temp);
                for (int instanceID = 0; instanceID < _slimeInstances.Length; instanceID++)
                {
                    var slime = _slimeInstances[instanceID];
                    if (!slime.Active)  continue;
                    var pos = slime.Center;
                    int controllerID = -1;
                    float minDst = float.MaxValue;
                    for (int j = 0; j < _controllerBuffer.Length; j++)
                    {
                        if (used[j]) continue;
                        var cl = _controllerBuffer[j];
                        var center = cl.Center;
                        float dst = math.lengthsq(center - pos);
                        if (dst < minDst)
                        {
                            minDst = dst;
                            controllerID = j;
                        }
                    }
                    used[controllerID] = true;
                    UpdateInstanceController(instanceID, controllerID);
                }
                
                for (int i = 0; i < _controllerBuffer.Length; i++)
                {
                    if (used[i]) continue;
                    var controller = _controllerBuffer[i];
                    float3 dir = math.normalizesafe(
                        math.lengthsq(controller.Velocity) < 1e-3f
                            ? (float3)trans.position - controller.Center
                            : controller.Velocity,
                        new float3(1, 0, 0));
                    // Reads the blurred grid the surface is extracted from, so the eye lands on the
                    // visible surface (droplets included) rather than on the raw gameplay field.
                    new Effects.RayInsectJob
                    {
                        GridLut = _gridLut,
                        Grid = _gridTempBuffer,
                        Result = _boundsBuffer,
                        Threshold = threshold,
                        Pos = controller.Center,
                        Dir = dir,
                        MinPos = minPos,
                    }.Schedule().Complete();
                    
                    float3 newPos = _boundsBuffer[0];
                    if (!math.all(math.isfinite(newPos)))
                        newPos = controller.Center + dir * controller.Radius * 0.5f;
                    
                    SlimeInstance slime = new SlimeInstance()
                    {
                        Active = true,
                        Center =  controller.Center,
                        Radius = controller.Radius,
                        Dir = dir,
                        Pos = newPos,
                        ControllerID = i,
                    };
                    if (_instancePool.Count > 0)
                        _slimeInstances[_instancePool.Pop()] = slime;
                    else
                        _slimeInstances.Add(slime);
                }
                used.Dispose();
            }
        }

        private void UpdateInstanceController(int instanceID, int controllerID)
        {
            var slime = _slimeInstances[instanceID];
            var controller = _controllerBuffer[controllerID];
            
            if (instanceID == _controlledInstance)
                controller.Velocity = _velocity * PBF_Utils.InvScale;

            slime.ControllerID = controllerID;
            float speed = 0.1f;
            slime.Radius = math.lerp(slime.Radius, controller.Radius, speed);
            slime.Center = math.lerp(slime.Center, controller.Center, speed);
            Vector3 vec = controller.Velocity;
            if (vec.sqrMagnitude > 1e-4f)
            {
                var newDir = Vector3.Slerp(slime.Dir, vec.normalized, speed);
                newDir.y = math.clamp(newDir.y, -0.2f, 0.5f);
                slime.Dir = newDir.normalized;
            }
            else
                slime.Dir = Vector3.Slerp(slime.Dir, new Vector3(slime.Dir.x, 0, slime.Dir.z), speed);
            
            // Same field the mesh is extracted from, so the eye stays on the visible surface.
            new Effects.RayInsectJob
            {
                GridLut = _gridLut,
                Grid = _gridTempBuffer,
                Result = _boundsBuffer,
                Threshold = threshold,
                Pos = controller.Center,
                Dir = slime.Dir,
                MinPos = minPos,
            }.Schedule().Complete();
            
            float3 newPos = _boundsBuffer[0];
            if (math.all(math.isfinite(newPos)))
                slime.Pos = Vector3.Lerp(slime.Pos + vec * PBF_Utils.DeltaTime, newPos, 0.1f);
            else
                slime.Pos = controller.Center;
            
            _slimeInstances[instanceID] = slime;
            
            if (instanceID == _controlledInstance)
            {
                controller.Center = trans.position * PBF_Utils.InvScale;
                _controllerBuffer[controllerID] = controller;
            }
        }

        private void Bubbles()
        {
            var handle = new Effects.GenerateBubblesJobs()
            {
                GridLut = _gridLut,
                Keys = _blockBuffer,
                Grid = _gridBuffer,
                BubblesStack = _bubblesPoolBuffer,
                BubblesBuffer = _bubblesBuffer,
                Speed = 0.01f * bubbleSpeed,
                Threshold = threshold * 1.2f,
                BlockCount = blockNum,
                MinPos = minPos,
                Seed = (uint)Time.frameCount,
            }.Schedule();

            handle = new Effects.BubblesViscosityJob()
            {
                CellTable = _cellTable,
                CellBounds = _cellBounds,
                Particles = _particles,
                VelocityR = _velocityBuffer,
                BubblesBuffer = _bubblesBuffer,
                Controllers = _controllerBuffer,
                ViscosityStrength = viscosityStrength / 50,
            }.Schedule(_bubblesBuffer.Length, batchCount, handle);

            handle = new Effects.UpdateBubblesJob()
            {
                GridLut = _gridLut,
                Grid = _gridBuffer,
                BubblesStack = _bubblesPoolBuffer,
                BubblesBuffer = _bubblesBuffer,
                Threshold = threshold * 1.2f,
                MinPos = minPos,
            }.Schedule(handle);
            
            handle.Complete();
        }

        void HandleMouseInteraction()
        {
            if (Input.GetKeyDown(KeyCode.P))
                _connect = true;
            
            if (Input.GetKeyDown(KeyCode.R))
            {
                for (int i = 0; i < _slimeInstances.Length; i++)
                {
                    if (!_slimeInstances[i].Active) continue;
                    _controlledInstance = i;
                    trans.position = _slimeInstances[i].Center * PBF_Utils.Scale;
                    break;
                }
            }
            
            // if (Input.GetKey(KeyCode.W))
            //     velocity += new float3(0, 0, 1);
            // if (Input.GetKey(KeyCode.S))
            //     velocity += new float3(0, 0, -1);
            // if (Input.GetKey(KeyCode.A))
            //     velocity += new float3(-1, 0, 0);
            // if (Input.GetKey(KeyCode.D))
            //     velocity += new float3(1, 0, 0);
            // if (Input.GetKeyDown(KeyCode.Space))
            //     _velocityY = new float3(0, 3, 0);
            // else
            //     _velocityY = pos.y > 1e-5f ? _velocityY + new float3(0, -5f, 0) * Time.deltaTime : float3.zero;
            _velocity = trans.GetComponent<Rigidbody>().linearVelocity;
            // pos += _velocity * Time.deltaTime;
            // pos.y = Mathf.Max(0, pos.y);
            // trans.position = pos;
        }

        private void OnDrawGizmos()
        {
            if (!Application.isPlaying)
                return;
            
            Gizmos.color = Color.yellow;
            Gizmos.DrawWireCube(_bounds.center, _bounds.size);
            if (gridDebug)
            {
                Gizmos.color = Color.blue;
                for (var i = 0; i < blockNum; i++)
                {
                    var block = _blockBuffer[i];
                    Vector3 blockMinPos = new Vector3(block.x, block.y, block.z) * PBF_Utils.CellSize * 0.4f +
                                          _bounds.min;
                    Vector3 size = new Vector3(PBF_Utils.CellSize, PBF_Utils.CellSize, PBF_Utils.CellSize) * 0.4f;
                    Gizmos.DrawWireCube(blockMinPos + size * 0.5f, size);
                }
            }

            if (componentDebug)
            {
                Gizmos.color = Color.green;
                for (var i = 0; i < _componentsBuffer.Length; i++)
                {
                    var c = _componentsBuffer[i];
                    var size = (c.BoundsMax - c.BoundsMin) * PBF_Utils.Scale;
                    var center = c.Center * PBF_Utils.Scale;
                    Gizmos.DrawWireCube((Vector3)center, size);
                }
                
                for (var i = 0; i < _slimeInstances.Length; i++)
                {
                    var slime = _slimeInstances[i];
                    if (!slime.Active) continue;
                    Gizmos.DrawWireSphere(slime.Center * PBF_Utils.Scale, slime.Radius * PBF_Utils.Scale);
#if UNITY_EDITOR
                    UnityEditor.Handles.Label(slime.Center * PBF_Utils.Scale, $"id:{i}");
#endif
                    if (_connect)
                        Gizmos.DrawLine(slime.Center * PBF_Utils.Scale + new float3(0, 0.1f, 0), trans.position + new Vector3(0, 0.1f, 0));
                }

                Gizmos.color = Color.cyan;
                for (var i = 0; i < _colliderBuffer.Length; i++)
                {
                    var c = _colliderBuffer[i];
                    Gizmos.DrawWireCube(c.Center * PBF_Utils.Scale, c.Extent * PBF_Utils.Scale * 2);
                }
            }
        }
    }
}
