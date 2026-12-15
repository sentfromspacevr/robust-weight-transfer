# Robust Weight Transfer for Blender

A Blender addon for getting smooth weight transfer results with just one click! 

Robust Weight Transfer can successfully transfer weights from the body, without needing additional weight painting work like smoothing in problem areas (between legs, between chest, armpits).

Weight transfer code is based on https://github.com/rin-23/RobustSkinWeightsTransferCode/tree/main

You can find a tutorial on the Jinxxy page of the addon https://jinxxy.com/SentFromSpaceVR/robust-weight-transfer

## Building

`uv run  --with ziglang -- bash tools/build_release.sh`
`uv run tools/package.py --version 1.2.0`

## Academic Work

This Blender addon is based on "Robust Skin Weights Transfer via Weight Inpainting" by Rinat Abdrashitov, Kim Raichstat, Jared Monsen and David Hill published at SIGGRAPH ASIA 2023

You can find the project page here https://www.dgp.toronto.edu/~rinat/projects/RobustSkinWeightsTransfer/index.html

When using the addon for academic work please cite them!

Changes to the original work:
- Allow flipped normals 
    - Handles solid meshes when vertex normals show into opposite direction of the vertex normals on the body
- Remesh using Robust Laplacian's point cloud Laplacian (During Point mode)
    - Workarounds `libigl.min_quad_with_fixed` failing during Inpaint when a disconnected mesh doesn't have any known values/matches



