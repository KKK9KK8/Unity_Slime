using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

namespace Slime
{
    // Owns one independent sparse field. The particle and bubble buffers belong to Slime_PBF.
    internal sealed class GpuSlimeSurface : IDisposable
    {
        private const int Count = PBF_Utils.Num;
        internal const int Capacity = Count * 8; // 5 samples span 2 blocks on each axis
        private const int Depth = ((Capacity + 1023) / 1024) * 8;
        private struct Face
        {
            public float3 Origin;
            public float Size;
            public float3 Direction;
            public float Padding;
        }

        private readonly List<ComputeBuffer> _owned = new();
        private readonly Face[] _faceData = new Face[32];
        private ComputeShader _cs;
        private RenderTexture _atlas;
        private Material _material, _eyeMaterial;
        private ComputeBuffer _velocities, _faces, _visible, _args, _counters, _particles;
        private int _clear, _bin, _smooth, _allocate, _clearField, _project, _blur, _pack, _bubbles, _eyes;
        private int _hashSize, _faceCount, _seed;
        private bool _pending;
        public int Blocks { get; private set; }
        public int LivingBubbles { get; private set; }

        private ComputeBuffer Allocate(int count, int stride, ComputeBufferType type = ComputeBufferType.Default)
        {
            var buffer = new ComputeBuffer(count, stride, type);
            _owned.Add(buffer);
            return buffer;
        }

        public void Initialize(ComputeBuffer particles, ComputeBuffer bubbles, Material surface, Material eyes)
        {
            var compute = Resources.Load<ComputeShader>("SlimeSurface");
            var shader = Resources.Load<Shader>("SlimeRaymarch");
            var faceShader = Resources.Load<Shader>("SlimeEyes");
            if (!SystemInfo.supportsComputeShaders || !SystemInfo.supportsInstancing ||
                !SystemInfo.supportsIndirectArgumentsBuffer || !SystemInfo.supports3DTextures ||
                !SystemInfo.SupportsRandomWriteOnRenderTextureFormat(RenderTextureFormat.RHalf) ||
                !compute || !shader || !shader.isSupported || !faceShader || !faceShader.isSupported)
                throw new NotSupportedException("Missing compute, indirect draw, RHalf 3D UAV or shader support.");

            _cs = Object.Instantiate(compute);
            _hashSize = Mathf.NextPowerOfTwo(Capacity * 4);
            _particles = particles;
            _velocities = Allocate(Count, 12);
            _faces = Allocate(_faceData.Length, 32);
            _visible = Allocate(Capacity, 16, ComputeBufferType.Append);
            _args = Allocate(1, 16, ComputeBufferType.IndirectArguments);
            _args.SetData(new uint[] { 36, 0, 0, 0 });
            _counters = Allocate(4, 4, ComputeBufferType.Raw | ComputeBufferType.IndirectArguments);
            var buffers = new Dictionary<string, ComputeBuffer>
            {
                ["_Particles"] = particles, ["_Velocities"] = _velocities,
                ["_Faces"] = _faces, ["_Visible"] = _visible,
                ["_Bubbles"] = bubbles, ["_Counters"] = _counters,
                ["_Heads"] = Allocate(_hashSize, 4), ["_Table"] = Allocate(_hashSize, 4),
                ["_Next"] = Allocate(Count, 4), ["_Kernels"] = Allocate(Count, 52),
                ["_Candidates"] = Allocate(Capacity, 16), ["_Keys"] = Allocate(Capacity, 12),
                ["_Raw"] = Allocate(Capacity * 64, 8), ["_Field"] = Allocate(Capacity * 64, 4)
            };

            int Bind(string name, params string[] names)
            {
                int kernel = _cs.FindKernel(name);
                if (kernel < 0 || !_cs.IsSupported(kernel)) throw new NotSupportedException(name);
                foreach (string key in names) _cs.SetBuffer(kernel, key, buffers[key]);
                return kernel;
            }

            _clear = Bind("Clear", "_Heads", "_Table", "_Counters");
            _bin = Bind("Bin", "_Particles", "_Heads", "_Next");
            _smooth = Bind("Smooth", "_Particles", "_Heads", "_Next", "_Kernels", "_Candidates");
            _allocate = Bind("Allocate", "_Candidates", "_Table", "_Keys", "_Counters");
            _clearField = Bind("ClearField", "_Raw");
            _project = Bind("Project", "_Kernels", "_Candidates", "_Table", "_Raw");
            _blur = Bind("Blur", "_Keys", "_Table", "_Candidates", "_Raw", "_Field");
            _pack = Bind("Pack", "_Keys", "_Table", "_Candidates", "_Field", "_Visible");
            _bubbles = Bind("Bubbles", "_Bubbles", "_Particles", "_Velocities", "_Table",
                "_Candidates", "_Raw", "_Heads", "_Next", "_Counters");
            _eyes = Bind("Eyes", "_Faces", "_Table", "_Candidates", "_Field");
            _atlas = new RenderTexture(256, 256, 0, RenderTextureFormat.RHalf, RenderTextureReadWrite.Linear)
            {
                dimension = TextureDimension.Tex3D, volumeDepth = Depth, enableRandomWrite = true,
                filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, useMipMap = false
            };
            if (!_atlas.Create()) throw new NotSupportedException("Failed to create density atlas.");
            _cs.SetTexture(_pack, "_Atlas", _atlas);
            _cs.SetInt("_Mask", _hashSize - 1);
            _cs.SetInt("_Count", Count);
            _cs.SetInt("_BubbleCount", PBF_Utils.BubblesCount);
            _cs.SetFloat("_Dt", PBF_Utils.DeltaTime);
            var empty = new Effects.Bubble[PBF_Utils.BubblesCount];
            for (int i = 0; i < empty.Length; i++) empty[i].LifeTime = -1;
            bubbles.SetData(empty);

            _material = new Material(shader);
            _material.CopyPropertiesFromMaterial(surface);
            _material.SetTexture("_Atlas", _atlas);
            _material.SetBuffer("_Visible", _visible);
            _material.SetFloat("_Voxel", PBF_Utils.Scale * PBF_Utils.CellSize);
            _material.SetVector("_InvAtlas", new Vector4(1f/256, 1f/256, 1f/Depth, 0));
            _eyeMaterial = new Material(faceShader);
            _eyeMaterial.CopyPropertiesFromMaterial(eyes);
            _eyeMaterial.enableInstancing = true;
            _eyeMaterial.SetBuffer("_Faces", _faces);
            _eyeMaterial.SetFloat("_Scale", PBF_Utils.Scale);
        }

        public void QueueFace(float3 origin, float3 direction, float size)
        {
            if (_faceCount >= _faceData.Length) return;
            _faceData[_faceCount++] = new Face
            {
                Origin = origin, Size = size,
                Direction = math.normalizesafe(direction, new float3(1,0,0)), Padding = 0
            };
        }

        public void Rebuild(NativeArray<Particle> particles, NativeArray<float3> velocities,
            bool aniso, float iso, float droplet, float spawnRate, float viscosity, float floorY)
        {
            _faceCount = 0;
            _particles.SetData(particles);
            _velocities.SetData(velocities);
            _material.SetFloat("_Iso", iso);
            _cs.SetFloat("_Iso", iso);
            _cs.SetFloat("_DropletRadius", droplet);
            _cs.SetInt("_Aniso", aniso ? 1 : 0);
            _cs.SetFloat("_FloorY", floorY);
            _cs.SetFloat("_SpawnRate", spawnRate);
            _cs.SetFloat("_Viscosity", viscosity);
            _cs.SetInt("_Seed", ++_seed);

            _cs.Dispatch(_clear, (_hashSize + 127) / 128, 1, 1);
            _cs.Dispatch(_bin, (Count + 63) / 64, 1, 1);
            _cs.Dispatch(_smooth, (Count + 63) / 64, 1, 1);
            _cs.Dispatch(_allocate, (Capacity + 127) / 128, 1, 1);
            _cs.DispatchIndirect(_clearField, _counters);
            _cs.Dispatch(_project, Count, 1, 1);
            _cs.DispatchIndirect(_blur, _counters);
            _visible.SetCounterValue(0);
            _cs.DispatchIndirect(_pack, _counters);
            ComputeBuffer.CopyCount(_visible, _args, sizeof(uint));
            _cs.Dispatch(_bubbles, (PBF_Utils.BubblesCount + 63) / 64, 1, 1);

            // Optional, delayed telemetry only. Neither drawing nor physics waits on it.
            if (!_pending && _seed % 10 == 1 && SystemInfo.supportsAsyncGPUReadback)
            {
                _pending = true;
                AsyncGPUReadback.Request(_counters, ReadCounters);
            }
        }

        private void ReadCounters(AsyncGPUReadbackRequest request)
        {
            _pending = false;
            if (request.hasError) return;
            var data = request.GetData<int>();
            Blocks = data[0];
            LivingBubbles = data[3];
        }

        public void ProjectEyes()
        {
            if (_faceCount == 0) return;
            _faces.SetData(_faceData, 0, 0, _faceCount);
            _cs.SetInt("_FaceCount", _faceCount);
            _cs.Dispatch(_eyes, 1, 1, 1);
        }

        public void Draw(Bounds bounds, Mesh eyes)
        {
            Graphics.DrawProceduralIndirect(_material, bounds, MeshTopology.Triangles, _args,
                0, null, null, ShadowCastingMode.On, true);
            if (eyes && _faceCount > 0)
                Graphics.DrawMeshInstancedProcedural(eyes, 0, _eyeMaterial, bounds, _faceCount,
                    null, ShadowCastingMode.Off);
        }

        public void Dispose()
        {
            foreach (var buffer in _owned) buffer.Release();
            _owned.Clear();
            if (_atlas) _atlas.Release();
            Object.Destroy(_atlas);
            Object.Destroy(_material);
            Object.Destroy(_eyeMaterial);
            Object.Destroy(_cs);
        }
    }
}
