Downloading [https\://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) to 'yolo26n.pt': 100% ━━━━━━━━━━━━ 5.3MB 103.4MB/s 0.1s

Ultralytics 8.4.227 🚀 Python-3.13.16 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)

**engine/trainer:** agnostic\_nms=False, amp=True, angle=1.0, augment=False, auto\_augment=randaugment, batch=16, bgr=0.0, box=7.5, cache=ram, cfg=None, channels\_last=None, classes=None, close\_mosaic=10, cls=0.5, cls\_pw=0.0, cls\_remap=True, compile=False, conf=None, copy\_paste=0.0, copy\_paste\_mode=flip, cos\_lr=False, cutmix=0.0, data=/content/data/yolo/data.yaml, degrees=0.0, deterministic=True, device=, dfl=1.5, dgrad=0.5, dis=6.0, distill\_model=None, dlam=1.0, dlog=1.0, dnn=False, dropout=0.0, dynamic=False, embed=None, epochs=50, erasing=0.4, exist\_ok=True, fliplr=0.5, flipud=0.0, format=torchscript, fraction=1.0, freeze=None, hsv\_h=0.015, hsv\_s=0.7, hsv\_v=0.4, imgsz=640, iou=None, kobj=1.0, line\_width=None, lr0=0.01, lrf=0.01, mask\_ratio=4, max\_det=300, mixup=0.0, mode=train, model=yolo26n.pt, momentum=0.937, mosaic=1.0, multi\_scale=0.0, name=yolo26n, nbs=64, nms=None, opset=None, optimize=False, optimizer=auto, overlap\_mask=True, patience=15, perspective=0.0, plots=True, pose=12.0, pretrained=True, profile=False, project=/content/drive/MyDrive/litterlens/runs, quantize=None, rect=False, resume=False, retina\_masks=False, rle=1.0, save=True, save\_conf=False, save\_crop=False, save\_dir=/content/drive/MyDrive/litterlens/runs/yolo26n, save\_frames=False, save\_json=False, save\_period=-1, save\_txt=False, scale=0.5, seed=42, shear=0.0, show=False, show\_boxes=True, show\_conf=True, show\_labels=True, simplify=True, single\_cls=False, source=None, split=val, stream\_buffer=False, task=detect, tile=False, tile\_overlap=0.2, time=None, tracker=tracktrack.yaml, translate=0.1, val=True, verbose=True, vid\_stride=1, visualize=False, warmup\_bias\_lr=0.1, warmup\_epochs=3.0, warmup\_momentum=0.8, weight\_decay=0.0005, workers=8, workspace=None

Downloading [https\://ultralytics.com/assets/Arial.ttf](https://ultralytics.com/assets/Arial.ttf) to '/root/.config/Ultralytics/Arial.ttf': 100% ━━━━━━━━━━━━ 755.1KB 23.8MB/s 0.0s

Overriding model.yaml nc=80 with nc=5

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;from  n    params  module                                       arguments&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;0                  \-1  1       464  ultralytics.nn.modules.conv.Conv             \[3, 16, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;1                  \-1  1      4672  ultralytics.nn.modules.conv.Conv             \[16, 32, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;2                  \-1  1      6640  ultralytics.nn.modules.block.C3k2            \[32, 64, 1, False, 0.25\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;3                  \-1  1     36992  ultralytics.nn.modules.conv.Conv             \[64, 64, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;4                  \-1  1     26080  ultralytics.nn.modules.block.C3k2            \[64, 128, 1, False, 0.25\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;5                  \-1  1    147712  ultralytics.nn.modules.conv.Conv             \[128, 128, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;6                  \-1  1     87040  ultralytics.nn.modules.block.C3k2            \[128, 128, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;7                  \-1  1    295424  ultralytics.nn.modules.conv.Conv             \[128, 256, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;8                  \-1  1    346112  ultralytics.nn.modules.block.C3k2            \[256, 256, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;9                  \-1  1    164608  ultralytics.nn.modules.block.SPPF            \[256, 256, 5, 3, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;10                  \-1  1    249728  ultralytics.nn.modules.block.C2PSA           \[256, 256, 1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;11                  \-1  1         0  torch.nn.modules.upsampling.Upsample         \[None, 2, 'nearest'\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;12             \[-1, 6\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;13                  \-1  1    119808  ultralytics.nn.modules.block.C3k2            \[384, 128, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;14                  \-1  1         0  torch.nn.modules.upsampling.Upsample         \[None, 2, 'nearest'\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;15             \[-1, 4\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;16                  \-1  1     34304  ultralytics.nn.modules.block.C3k2            \[256, 64, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;17                  \-1  1     36992  ultralytics.nn.modules.conv.Conv             \[64, 64, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;18            \[-1, 13\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;19                  \-1  1     95232  ultralytics.nn.modules.block.C3k2            \[192, 128, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;20                  \-1  1    147712  ultralytics.nn.modules.conv.Conv             \[128, 128, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;21            \[-1, 10\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;22                  \-1  1    463104  ultralytics.nn.modules.block.C3k2            \[384, 256, 1, True, 0.5, True\]

&nbsp;23        \[16, 19, 22\]  1    243126  ultralytics.nn.modules.head.Detect           \[5, 1, True, \[64, 128, 256\]\]&nbsp;&nbsp;

YOLO26n summary: 260 layers, 2,505,750 parameters, 2,505,750 gradients, 5.9 GFLOPs

&nbsp;

Transferred 696/708 items from pretrained weights

**AMP:** running Automatic Mixed Precision (AMP) checks...

**AMP:** checks passed ✅

**train:** Fast image access ✅ (ping: 0.0±0.0 ms, read: 111.8±32.7 MB/s, size: 3109.5 KB)

**train:** Scanning /content/data/yolo/labels/train... 1050 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 1050/1050 119.0it/s 8.8s

**train:** New cache created: /content/data/yolo/labels/train.cache

WARNING ⚠️ cache='ram' may produce non-deterministic training results. Consider cache='disk' as a deterministic alternative if your disk space allows.

**train:** Caching images (0.9GB RAM): 100% ━━━━━━━━━━━━ 1050/1050 10.1it/s 1:44

**albumentations:** Blur(p=0.01, blur\_limit=(3, 7)), MedianBlur(p=0.01, blur\_limit=(3, 7)), ToGray(p=0.01, method='weighted\_average', num\_output\_channels=3), CLAHE(p=0.01, clip\_limit=(1.0, 4.0), tile\_grid\_size=(8, 8))

**val:** Fast image access ✅ (ping: 0.0±0.0 ms, read: 200.8±29.3 MB/s, size: 2368.8 KB)

**val:** Scanning /content/data/yolo/labels/val... 225 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 225/225 218.0it/s 1.0s

**val:** New cache created: /content/data/yolo/labels/val.cache

WARNING ⚠️ cache='ram' may produce non-deterministic training results. Consider cache='disk' as a deterministic alternative if your disk space allows.

**val:** Caching images (0.2GB RAM): 100% ━━━━━━━━━━━━ 225/225 9.7it/s 23.3s

**optimizer:** 'optimizer=auto' found, ignoring 'lr0=0.01' and determining best 'optimizer' and 'lr0' automatically...&nbsp;

**optimizer:** AdamW(lr=0.001111, momentum=0.9) with parameter groups 114 weight(decay=0.0), 126 weight(decay=0.0005), 126 bias(decay=0.0)

Plotting labels to /content/drive/MyDrive/litterlens/runs/yolo26n/labels.jpg...&nbsp;

Using 1050 train, 225 val images for fraction=1.0 at imgsz=640

Using 2 dataloader workers

Logging results to **/content/drive/MyDrive/litterlens/runs/yolo26n**

Starting training for 50 epochs...

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1/50       2.6G      1.553      9.723   0.006503         89        640: 100% ━━━━━━━━━━━━ 66/66 2.6it/s 25.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 2.8it/s 2.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.514      0.147      0.094     0.0647

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2/50      3.26G      1.557      3.952   0.006688         69        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.7it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.416      0.243      0.162      0.104

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;3/50      3.26G      1.594      3.008   0.007361         57        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.9it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.213      0.212      0.152     0.0995

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;4/50      3.26G      1.652      2.757   0.007373         27        640: 100% ━━━━━━━━━━━━ 66/66 3.7it/s 17.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.5it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.209      0.215      0.162      0.111

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;5/50      3.26G      1.643      2.609   0.007408         77        640: 100% ━━━━━━━━━━━━ 66/66 3.7it/s 17.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.195       0.22      0.149      0.102

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;6/50      3.26G      1.637        2.5   0.007216         60        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 17.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.211      0.272      0.161      0.105

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;7/50      3.26G      1.596      2.389   0.007292         33        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.0it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.245      0.209      0.157      0.103

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;8/50      3.26G      1.614      2.397    0.00734         47        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.9it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.24      0.227      0.176      0.126

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;9/50      3.26G      1.539      2.272   0.006565         66        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.304      0.195      0.182      0.123

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;10/50      3.26G       1.56      2.227   0.006844         56        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.228      0.279        0.2      0.143

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;11/50      3.26G      1.526      2.152   0.006512         56        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.0it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.357      0.212      0.197      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;12/50      3.26G      1.578      2.172   0.006547         62        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.266      0.147      0.162      0.102

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;13/50      3.26G       1.52       2.07   0.006348         73        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.229      0.204      0.165      0.115

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;14/50      3.26G      1.516      2.067   0.006599         91        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.28      0.199      0.184      0.127

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;15/50      3.26G      1.528      2.004   0.006489         35        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.5it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.26      0.226      0.198      0.143

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;16/50      3.26G      1.504      1.972   0.006104         23        640: 100% ━━━━━━━━━━━━ 66/66 3.6it/s 18.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.421      0.219      0.226      0.162

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;17/50      3.26G      1.464      1.897   0.006161         49        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.265      0.226      0.193      0.139

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;18/50      3.26G      1.477      1.884   0.006358         25        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.266      0.254      0.221       0.16

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;19/50      3.26G      1.439      1.788   0.005909         49        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.2it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.244      0.266      0.216      0.155

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;20/50      3.26G      1.477      1.822   0.006214         34        640: 100% ━━━━━━━━━━━━ 66/66 3.8it/s 17.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.273      0.202      0.192      0.139

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;21/50      3.26G      1.446      1.747    0.00594         77        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.6it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.287      0.248       0.21      0.151

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;22/50      3.26G      1.469      1.778   0.006029         38        640: 100% ━━━━━━━━━━━━ 66/66 4.0it/s 16.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.245      0.253      0.194      0.145

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;23/50      3.26G      1.436      1.691   0.005796         47        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.3it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.308      0.247      0.218      0.149

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;24/50      3.26G       1.43      1.727   0.005782         52        640: 100% ━━━━━━━━━━━━ 66/66 3.6it/s 18.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.7it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.332      0.197      0.209      0.154

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;25/50      3.26G      1.412      1.652   0.005753         42        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.256      0.254      0.207      0.149

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;26/50      3.26G      1.445      1.686   0.005683         30        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 17.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.327      0.233      0.214      0.159

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;27/50      3.26G      1.429      1.627   0.005621         54        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 17.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.2it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.232      0.234      0.189      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;28/50      3.26G      1.403      1.577   0.005697         47        640: 100% ━━━━━━━━━━━━ 66/66 3.7it/s 17.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.9it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.252      0.251      0.211      0.152

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;29/50      3.26G      1.431      1.599   0.005672         56        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.299      0.217      0.195      0.145

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;30/50      3.26G      1.386      1.561     0.0054         37        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 17.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.3it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.281      0.207      0.189      0.136

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss    l1\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;31/50      3.26G      1.383      1.498   0.005434         46        640: 100% ━━━━━━━━━━━━ 66/66 3.9it/s 16.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.8it/s 1.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.348      0.194      0.203      0.146

**EarlyStopping:** Training stopped early as no improvement observed in last 15 epochs. Best results observed at epoch 16, best model saved as best.pt.

To update EarlyStopping(patience=15) pass a new patience value, i.e. \`patience=300\` or use \`patience=0\` to disable EarlyStopping.

&nbsp;

31 epochs completed in 0.170 hours.

Optimizer stripped from /content/drive/MyDrive/litterlens/runs/yolo26n/weights/last.pt, 5.4MB

Optimizer stripped from /content/drive/MyDrive/litterlens/runs/yolo26n/weights/best.pt, 5.4MB

&nbsp;

Validating /content/drive/MyDrive/litterlens/runs/yolo26n/weights/best.pt...

Ultralytics 8.4.227 🚀 Python-3.13.16 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)

YOLO26n summary (fused): 121 layers, 2,390,707 parameters, 0 gradients, 5.4 GFLOPs

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 1.7it/s 4.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.414      0.218      0.225      0.161

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;plastic        174        403      0.541      0.377      0.391      0.271

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;paper         44         59      0.457      0.424       0.35      0.266

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;metal         41         92      0.654      0.272      0.317      0.237

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;glass         13         15          0          0     0.0106    0.00333

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;other         85        254      0.416     0.0197     0.0581     0.0291

Speed: 0.3ms preprocess, 13.8ms inference, 0.0ms loss, 2.4ms postprocess per image

Results saved to **/content/drive/MyDrive/litterlens/runs/yolo26n**

\[yolo26n\] best weights: /content/drive/MyDrive/litterlens/runs/yolo26n/weights/best.pt

&nbsp;

&nbsp;