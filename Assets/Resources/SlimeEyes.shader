Shader "Slime/GPU Eyes"
{
    Properties
    {
        _Texture2D("Eyes", 2D) = "white" {}
        _Color("Color", Color) = (1,1,1,1)
        _Color_1("Back tint", Color) = (0.3,0.9,0.8,0)
    }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent+2" "RenderType"="Transparent" }
        Pass
        {
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            ZTest Always // ClipBehindOpaqueScene ignores the shell.
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "../Slime/SlimeEffectDepth.hlsl"

            struct Face { float3 origin; float size; float3 dir; float pad; };
            StructuredBuffer<Face> _Faces;
            TEXTURE2D(_Texture2D);
            SAMPLER(sampler_Texture2D);
            float4 _Color, _Color_1;
            float _Scale;

            struct Varyings
            {
                float4 cs : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 normal : TEXCOORD1;
                float3 ws : TEXCOORD2;
            };

            Varyings Vert(float3 pos : POSITION, float3 normal : NORMAL, float2 uv : TEXCOORD0, uint id : SV_InstanceID)
            {
                Face face = _Faces[id];
                // Quaternion.LookRotation(-dir) in the original face draw.
                float3 z = -face.dir;
                float3 x = normalize(cross(float3(0,1,0),z));
                float3x3 basis = float3x3(x,cross(z,x),z);
                Varyings o;
                o.ws = face.origin*_Scale + mul(pos,basis)*face.size;
                o.cs = TransformWorldToHClip(o.ws);
                o.normal = mul(normal,basis);
                o.uv = uv;
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                ClipBehindOpaqueScene(i.cs);
                float nv = dot(normalize(i.normal),GetWorldSpaceNormalizeViewDir(i.ws));
                float3 tint = lerp(_Color_1.rgb,1,smoothstep(-0.1,0.1,nv));
                return half4(tint*_Color.rgb,SAMPLE_TEXTURE2D(_Texture2D,sampler_Texture2D,i.uv).a);
            }
            ENDHLSL
        }
    }
}
