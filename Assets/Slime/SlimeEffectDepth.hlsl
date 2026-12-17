#ifndef SLIME_EFFECT_DEPTH_INCLUDED
#define SLIME_EFFECT_DEPTH_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"

// The live depth buffer now includes the transparent slime shell. Its internal
// effects should still be visible through it, but never through opaque geometry.
// URP copies the opaque depth before the transparent passes in this project.
void ClipBehindOpaqueScene(float4 positionCS)
{
    float sceneDepth = SampleSceneDepth(GetNormalizedScreenSpaceUV(positionCS));
    #if UNITY_REVERSED_Z
        clip(positionCS.z - sceneDepth);
    #else
        clip(sceneDepth - positionCS.z);
    #endif
}

#endif
