Shader "Slime/GPU Surface"
{
    // Same inputs as slimeMat.shadergraph. The GPU material copies the live Slime material.
    Properties
    {
        _Color("Color", Color) = (0,1,0.73,1)
        _Color_1("Transmitted Color", Color) = (0.5,1,0.68,1)
        _Float("Refraction", Float) = -0.05
        _smoothness("Smoothness", Range(0,1)) = 0.67
        _clearCoat("Clear coat", Range(0,1)) = 0.64
        _multiplier("Absorption", Float) = 2.72
    }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" }
        HLSLINCLUDE
        #define _SURFACE_TYPE_TRANSPARENT 1
        #define _CLEARCOAT 1
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

        StructuredBuffer<int4> _Visible;
        Texture3D<float> _Atlas;
        SamplerState sampler_Atlas;
        CBUFFER_START(UnityPerMaterial)
            float4 _Color, _Color_1;
            float _Float, _smoothness, _clearCoat, _multiplier;
            float3 _InvAtlas;
            float _Voxel, _Iso;
        CBUFFER_END

        struct Proxy
        {
            float4 cs : SV_POSITION;
            float3 local : TEXCOORD0;
            nointerpolation float3 origin : TEXCOORD1;
            nointerpolation float3 uvOrigin : TEXCOORD2;
            nointerpolation float3 span : TEXCOORD3;
        };

        static const uint corners[36] = {
            0,2,1, 2,3,1, 4,5,6, 6,5,7, 0,4,2, 2,4,6,
            1,3,5, 5,3,7, 0,1,4, 4,1,5, 2,6,3, 3,6,7
        };

        Proxy Vert(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
        {
            int4 block = _Visible[instance];
            uint c = corners[vertex];
            Proxy o;
            // Pack supplies one extra cell on exposed negative faces, edges or corners.
            uint tile = (uint)block.w >> 3;
            float3 pad = float3(block.w&1,(block.w>>1)&1,(block.w>>2)&1);
            o.span = 4+pad;
            o.origin = (float3(block.xyz)*4-pad)*_Voxel;
            o.uvOrigin = (float3(tile&31,(tile>>5)&31,tile>>10)*8+2.5-pad)*_InvAtlas;
            // Cover the full pixel at shared faces under MSAA. Only the raster
            // proxy grows; Trace intersects the exact, unexpanded cell bounds.
            float3 center = o.origin + 0.5*o.span*_Voxel;
            float w = abs(TransformWorldToHClip(center).w);
            float guard = min(0.25, 2*w / max(1e-5,abs(UNITY_MATRIX_P._m11)*_ScaledScreenParams.y*_Voxel));
            o.local = float3(c&1,(c>>1)&1,c>>2)*(o.span+2*guard)-guard;
            o.cs = TransformWorldToHClip(o.origin+o.local*_Voxel);
            return o;
        }

        float Density(float3 uv) { return _Atlas.SampleLevel(sampler_Atlas,uv,0); }

        // A proxy covers up to five cells per axis. Search for an entering crossing,
        // including the final partial interval at the shared face of two blocks.
        void Trace(Proxy p, float3 dir, out float3 hit, out float3 normal)
        {
            float3 positive = step(0,dir);
            float3 inv = rcp(max(abs(dir),1e-7));
            float3 nearT = lerp(p.local-p.span,-p.local,positive)*inv;
            float3 farT = lerp(p.local,p.span-p.local,positive)*inv;
            float entry = max(nearT.x,max(nearT.y,nearT.z));
            float endT = min(farT.x,min(farT.y,farT.z))-entry;
            clip(endT);
            float3 start = clamp(p.local+dir*entry,0,p.span);
            float3 uv = p.uvOrigin+start*_InvAtlas;
            float3 dv = dir*_InvAtlas;
            float last = Density(uv);
            float t0 = 0, tHit = -1;
            [loop] for (int j=1; j<=18; j++)
            {
                float t = min(j*0.5,endT);
                float f = Density(uv+t*dv);
                if (f>_Iso && last<=_Iso)
                {
                    float mid = (t+t0)*0.5;
                    float fm = Density(uv+mid*dv);
                    if (fm>_Iso) { t=mid; f=fm; }
                    else { t0=mid; last=fm; }
                    tHit = lerp(t0,t,saturate((_Iso-last)/max(1e-6,f-last)));
                    break;
                }
                if (t>=endT) break;
                last=f;
                t0=t;
            }
            clip(tHit);
            hit = p.origin+(start+dir*tHit)*_Voxel;
            float3 u = uv+dv*tHit;
            float3 x=float3(_InvAtlas.x,0,0), y=float3(0,_InvAtlas.y,0), z=float3(0,0,_InvAtlas.z);
            normal = SafeNormalize(float3(Density(u-x)-Density(u+x), Density(u-y)-Density(u+y), Density(u-z)-Density(u+z)));
        }
        ENDHLSL

        Pass
        {
            Name "SlimeForward"
            Tags { "LightMode"="UniversalForwardOnly" }
            Cull Back
            // _Visible is appended in GPU execution order. Resolve overlaps at
            // the ray hit (SV_Depth), never by proxy order. Frag already
            // composites the refracted opaque scene into the final colour.
            ZTest LEqual
            ZWrite On
            Blend Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BLENDING
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BOX_PROJECTION
            #pragma multi_compile_fog
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareOpaqueTexture.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"

            float EyeDepth(float2 uv)
            {
                float z = SampleSceneDepth(uv);
                return IsPerspectiveProjection() ? LinearEyeDepth(z,_ZBufferParams) : LinearDepthToEyeDepth(z);
            }

            half4 Frag(Proxy p, out float depth : SV_Depth) : SV_Target
            {
                float3 view = GetWorldSpaceNormalizeViewDir(p.origin+p.local*_Voxel);
                float3 hit, normal;
                Trace(p,-view,hit,normal);
                float4 cs = TransformWorldToHClip(hit);
                depth = cs.z/cs.w;
                float2 uv = GetNormalizedScreenSpaceUV(p.cs);
                float eye = -TransformWorldToView(hit).z;
                float2 offset = TransformWorldToViewDir(normal).xy*(_Float*saturate(EyeDepth(uv)-eye));
                float2 refracted = saturate(uv+offset);
                float thickness = saturate(EyeDepth(refracted)-eye);
                half3 background = SampleSceneColor(lerp(uv,refracted,saturate(thickness*1000)));
                half3 transmitted = background*lerp(_Color_1.rgb,1,exp(-_multiplier*thickness));
                float nv = dot(normal,view);
                float rim = 1-0.6*nv*nv;
                rim *= rim;

                InputData lighting = (InputData)0;
                lighting.positionWS = hit;
                lighting.normalWS = normal;
                lighting.viewDirectionWS = view;
                lighting.shadowCoord = TransformWorldToShadowCoord(hit);
                lighting.bakedGI = SampleSH(normal);
                lighting.normalizedScreenSpaceUV = uv;
                lighting.shadowMask = 1;
                SurfaceData surface = (SurfaceData)0;
                surface.albedo = _Color.rgb*rim*rim;
                surface.emission = transmitted*(1-rim);
                surface.occlusion = surface.alpha = 1;
                surface.smoothness = _smoothness;
                surface.clearCoatMask = _clearCoat;
                surface.clearCoatSmoothness = 1;
                half4 color = UniversalFragmentPBR(lighting,surface);
                color.rgb = MixFog(color.rgb,ComputeFogFactor(cs.z));
                return color;
            }
            ENDHLSL
        }
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode"="ShadowCaster" }
            Cull Back
            ZWrite On
            ColorMask 0
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Shadow
            #pragma multi_compile _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            float3 _LightDirection, _LightPosition;
            float Shadow(Proxy p) : SV_Depth
            {
                #if defined(_CASTING_PUNCTUAL_LIGHT_SHADOW)
                    float3 light = normalize(_LightPosition-p.origin-p.local*_Voxel);
                #else
                    float3 light = _LightDirection;
                #endif
                float3 hit, normal;
                Trace(p,-light,hit,normal);
                float4 cs = ApplyShadowClamping(TransformWorldToHClip(ApplyShadowBias(hit,normal,light)));
                return cs.z/cs.w;
            }
            ENDHLSL
        }
    }
}
