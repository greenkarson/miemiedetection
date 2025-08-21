python tools/convert_weights.py -f exps/ppyolo/ppyolo_r18vd.py -c ppyolo_r18vd_coco.pdparams -oc ppyolo_r18vd_coco.pth -nc 80
python tools/demo.py image -f exps/ppyolo/ppyolo_r18vd.py -c ppyolo_r18vd_coco.pth --path assets/000000000019.jpg --conf 0.15 --tsize 416 --save_result --device gpu
python tools/export_onnx.py --output-name ppyolo_r18vd_coco.onnx -f exps/ppyolo/ppyolo_r18vd.py -c ppyolo_r18vd_coco.pth

python tools/convert_weights.py -f exps/ppyolo/ppyolov2_r50vd_365e.py -c ppyolov2_r50vd_dcn_365e_coco.pdparams -oc ppyolov2_r50vd_365e.pth -nc 80
python tools/demo.py image -f exps/ppyolo/ppyolov2_r50vd_365e.py -c ppyolov2_r50vd_365e.pth --path assets/000000000019.jpg --conf 0.15 --tsize 640 --save_result --device gpu
python tools/export_onnx.py --output-name ppyolov2_r50vd_365e.onnx -f exps/ppyolo/ppyolov2_r50vd_365e.py -c ppyolov2_r50vd_365e.pth --no-onnxsim --opset 14

python tools/trt.py -f exps/ppyolo/ppyolov2_r50vd_365e.py -c ppyolov2_r50vd_365e.pth

# 报错正常

2025-08-05 13:44:28.534 | ERROR    | __main__:<module>:212 - An error has been caught in function '<module>', process 'MainProcess' (245138), thread 'MainThread' (140471564698816):
Traceback (most recent call last):

  File "/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/onnx/utils.py", line 1652, in _export
    _C._check_onnx_proto(proto, full_check=True)
    │  │                 └ b'\x08\x06\x12\x07pytorch\x1a\x061.13.1:\xff\xec\x8ch\nf\n&backbone.res5.res5a.branch2b.conv.bias\x12&backbone.res5.res5c.bra...
    │  └ <built-in method _check_onnx_proto of PyCapsule object at 0x7fc1878967e0>
    └ <module 'torch._C' from '/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/_C.cpython-39-x86_64-linux-gn...

RuntimeError: No Op registered for DCNv2 with domain_version of 11

==> Context: Bad node spec for node. Name: /backbone/res5/res5a/branch2b/conv/DCNv2 OpType: DCNv2


During handling of the above exception, another exception occurred:


Traceback (most recent call last):

> File "/mnt/quedoulin/github_code/miemiedetection/tools/export_onnx.py", line 212, in <module>
    main()
    └ <function main at 0x7fc12157be50>

  File "/mnt/quedoulin/github_code/miemiedetection/tools/export_onnx.py", line 140, in main
    torch.onnx.export(
    │     │    └ <function export at 0x7fc12218c9d0>
    │     └ <module 'torch.onnx' from '/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/onnx/__init__.py'>
    └ <module 'torch' from '/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/__init__.py'>

  File "/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/onnx/utils.py", line 504, in export
    _export(
    └ <function _export at 0x7fc1221918b0>
  File "/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/onnx/utils.py", line 1654, in _export
    raise errors.CheckerError(e)
          │      └ <class 'torch.onnx.errors.CheckerError'>
          └ <module 'torch.onnx.errors' from '/mnt/software/anaconda3/envs/qdl_dev/lib/python3.9/site-packages/torch/onnx/errors.py'>

torch.onnx.errors.CheckerError: No Op registered for DCNv2 with domain_version of 11

==> Context: Bad node spec for node. Name: /backbone/res5/res5a/branch2b/conv/DCNv2 OpType: DCNv2