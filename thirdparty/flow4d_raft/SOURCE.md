# Source

Copied from local Flow4DGS-SLAM @ ecb4e94c4a3dc3b06430bfb73c528393b3403178,
`RAFT/{raft,extractor,update,corr}.py` and `RAFT/utils/utils.py`.
This is the RAFT network used by that implementation, not a second CUDA
rasterizer. Network logic is retained unchanged (trailing whitespace normalized); the utils package initializer
omits unused visualization/file-format imports. No license file was
present in that local RAFT directory; review upstream RAFT licensing before
redistributing outside this research workspace. Weights are external and
are not committed. The backend wrapper constructs one network, not one per
camera, and returns flow in original image pixels.
