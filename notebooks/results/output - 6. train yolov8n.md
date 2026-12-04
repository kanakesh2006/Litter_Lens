Downloading [https\://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt) to 'yolov8n.pt': 100% ━━━━━━━━━━━━ 6.2MB 103.1MB/s 0.1s

Ultralytics 8.4.227 🚀 Python-3.13.16 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)

**engine/trainer:** agnostic\_nms=False, amp=True, angle=1.0, augment=False, auto\_augment=randaugment, batch=16, bgr=0.0, box=7.5, cache=ram, cfg=None, channels\_last=None, classes=None, close\_mosaic=10, cls=0.5, cls\_pw=0.0, cls\_remap=True, compile=False, conf=None, copy\_paste=0.0, copy\_paste\_mode=flip, cos\_lr=False, cutmix=0.0, data=/content/data/yolo/data.yaml, degrees=0.0, deterministic=True, device=, dfl=1.5, dgrad=0.5, dis=6.0, distill\_model=None, dlam=1.0, dlog=1.0, dnn=False, dropout=0.0, dynamic=False, embed=None, epochs=50, erasing=0.4, exist\_ok=True, fliplr=0.5, flipud=0.0, format=torchscript, fraction=1.0, freeze=None, hsv\_h=0.015, hsv\_s=0.7, hsv\_v=0.4, imgsz=640, iou=None, kobj=1.0, line\_width=None, lr0=0.01, lrf=0.01, mask\_ratio=4, max\_det=300, mixup=0.0, mode=train, model=yolov8n.pt, momentum=0.937, mosaic=1.0, multi\_scale=0.0, name=yolov8n, nbs=64, nms=None, opset=None, optimize=False, optimizer=auto, overlap\_mask=True, patience=15, perspective=0.0, plots=True, pose=12.0, pretrained=True, profile=False, project=/content/drive/MyDrive/litterlens/runs, quantize=None, rect=False, resume=False, retina\_masks=False, rle=1.0, save=True, save\_conf=False, save\_crop=False, save\_dir=/content/drive/MyDrive/litterlens/runs/yolov8n, save\_frames=False, save\_json=False, save\_period=-1, save\_txt=False, scale=0.5, seed=42, shear=0.0, show=False, show\_boxes=True, show\_conf=True, show\_labels=True, simplify=True, single\_cls=False, source=None, split=val, stream\_buffer=False, task=detect, tile=False, tile\_overlap=0.2, time=None, tracker=tracktrack.yaml, translate=0.1, val=True, verbose=True, vid\_stride=1, visualize=False, warmup\_bias\_lr=0.1, warmup\_epochs=3.0, warmup\_momentum=0.8, weight\_decay=0.0005, workers=8, workspace=None

Overriding model.yaml nc=80 with nc=5

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;from  n    params  module                                       arguments&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;0                  \-1  1       464  ultralytics.nn.modules.conv.Conv             \[3, 16, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;1                  \-1  1      4672  ultralytics.nn.modules.conv.Conv             \[16, 32, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;2                  \-1  1      7360  ultralytics.nn.modules.block.C2f             \[32, 32, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;3                  \-1  1     18560  ultralytics.nn.modules.conv.Conv             \[32, 64, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;4                  \-1  2     49664  ultralytics.nn.modules.block.C2f             \[64, 64, 2, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;5                  \-1  1     73984  ultralytics.nn.modules.conv.Conv             \[64, 128, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;6                  \-1  2    197632  ultralytics.nn.modules.block.C2f             \[128, 128, 2, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;7                  \-1  1    295424  ultralytics.nn.modules.conv.Conv             \[128, 256, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;8                  \-1  1    460288  ultralytics.nn.modules.block.C2f             \[256, 256, 1, True\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;&nbsp;9                  \-1  1    164608  ultralytics.nn.modules.block.SPPF            \[256, 256, 5\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;10                  \-1  1         0  torch.nn.modules.upsampling.Upsample         \[None, 2, 'nearest'\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;11             \[-1, 6\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;12                  \-1  1    148224  ultralytics.nn.modules.block.C2f             \[384, 128, 1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;13                  \-1  1         0  torch.nn.modules.upsampling.Upsample         \[None, 2, 'nearest'\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;14             \[-1, 4\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;15                  \-1  1     37248  ultralytics.nn.modules.block.C2f             \[192, 64, 1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;16                  \-1  1     36992  ultralytics.nn.modules.conv.Conv             \[64, 64, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;17            \[-1, 12\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;18                  \-1  1    123648  ultralytics.nn.modules.block.C2f             \[192, 128, 1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;19                  \-1  1    147712  ultralytics.nn.modules.conv.Conv             \[128, 128, 3, 2\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;20             \[-1, 9\]  1         0  ultralytics.nn.modules.conv.Concat           \[1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;21                  \-1  1    493056  ultralytics.nn.modules.block.C2f             \[384, 256, 1\]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;

&nbsp;22        \[15, 18, 21\]  1    752287  ultralytics.nn.modules.head.Detect           \[5, 16, None, \[64, 128, 256\]\]&nbsp;

Model summary: 129 layers, 3,011,823 parameters, 3,011,807 gradients, 8.2 GFLOPs

&nbsp;

Transferred 349/355 items from pretrained weights

Freezing layer 'model.22.dfl.conv.weight'

**AMP:** running Automatic Mixed Precision (AMP) checks...

**AMP:** checks passed ✅

**train:** Fast image access ✅ (ping: 0.0±0.0 ms, read: 3904.5±763.0 MB/s, size: 3109.5 KB)

**train:** Scanning /content/data/yolo/labels/train.cache... 1050 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 1050/1050 293.6Mit/s 0.0s

WARNING ⚠️ cache='ram' may produce non-deterministic training results. Consider cache='disk' as a deterministic alternative if your disk space allows.

**train:** Caching images (0.9GB RAM): 100% ━━━━━━━━━━━━ 1050/1050 9.6it/s 1:49

**albumentations:** Blur(p=0.01, blur\_limit=(3, 7)), MedianBlur(p=0.01, blur\_limit=(3, 7)), ToGray(p=0.01, method='weighted\_average', num\_output\_channels=3), CLAHE(p=0.01, clip\_limit=(1.0, 4.0), tile\_grid\_size=(8, 8))

**val:** Fast image access ✅ (ping: 0.0±0.0 ms, read: 3161.4±644.5 MB/s, size: 2368.8 KB)

**val:** Scanning /content/data/yolo/labels/val.cache... 225 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 225/225 44.9Mit/s 0.0s

WARNING ⚠️ cache='ram' may produce non-deterministic training results. Consider cache='disk' as a deterministic alternative if your disk space allows.

**val:** Caching images (0.2GB RAM): 100% ━━━━━━━━━━━━ 225/225 9.8it/s 22.9s

**optimizer:** 'optimizer=auto' found, ignoring 'lr0=0.01' and determining best 'optimizer' and 'lr0' automatically...&nbsp;

**optimizer:** AdamW(lr=0.001111, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)

Plotting labels to /content/drive/MyDrive/litterlens/runs/yolov8n/labels.jpg...&nbsp;

Using 1050 train, 225 val images for fraction=1.0 at imgsz=640

Using 2 dataloader workers

Logging results to **/content/drive/MyDrive/litterlens/runs/yolov8n**

Starting training for 50 epochs...

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1/50      2.15G      1.324      4.281      1.241         89        640: 100% ━━━━━━━━━━━━ 66/66 4.1it/s 16.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 2.2it/s 3.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.16       0.17      0.102     0.0682

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2/50      2.72G      1.314      2.505      1.211         69        640: 100% ━━━━━━━━━━━━ 66/66 4.8it/s 13.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.2it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.107      0.195      0.073      0.047

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;3/50      2.72G      1.348      2.341      1.249         57        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.9it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.124      0.178     0.0969     0.0619

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;4/50      2.72G      1.382      2.208      1.242         27        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.159      0.186      0.126     0.0806

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;5/50      2.72G      1.377      2.162       1.24         77        640: 100% ━━━━━━━━━━━━ 66/66 4.3it/s 15.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.1it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.181      0.249      0.123     0.0792

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;6/50      2.72G       1.34      2.069      1.211         60        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.3it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.248      0.206      0.122     0.0777

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;7/50      2.72G       1.31      2.029      1.208         33        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.1it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.205      0.223      0.151     0.0992

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;8/50      2.72G      1.317      2.006      1.196         47        640: 100% ━━━━━━━━━━━━ 66/66 4.3it/s 15.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.9it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.166      0.205      0.145     0.0965

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;9/50      2.72G      1.222      1.914      1.151         66        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.0it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.226      0.168      0.135     0.0872

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;10/50      2.72G      1.263      1.885      1.173         56        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.5it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.215      0.268       0.15     0.0978

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;11/50      2.72G      1.209      1.796      1.142         56        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.6it/s 1.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.203      0.211      0.158      0.105

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;12/50      2.72G      1.247      1.845      1.147         62        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 15.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.4it/s 2.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.192      0.173      0.152      0.103

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;13/50      2.72G      1.208       1.74      1.141         73        640: 100% ━━━━━━━━━━━━ 66/66 4.8it/s 13.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.3it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.218      0.227      0.158      0.106

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;14/50      2.72G      1.175      1.737      1.124         91        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 14.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.0it/s 2.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.27      0.192      0.172      0.112

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;15/50      2.72G      1.169      1.695      1.119         35        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 14.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.2it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.236      0.198      0.155      0.103

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;16/50      2.72G      1.174      1.677      1.118         23        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.2it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.222      0.232      0.171       0.11

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;17/50      2.72G      1.151      1.593      1.103         49        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.8it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.234       0.23      0.189      0.123

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;18/50      2.72G      1.139      1.599      1.102         25        640: 100% ━━━━━━━━━━━━ 66/66 4.3it/s 15.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.5it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.266      0.233      0.192      0.135

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;19/50      2.72G      1.102      1.524      1.087         49        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 14.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.9it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.267      0.202      0.184      0.127

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;20/50      2.72G      1.123      1.556      1.102         34        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 15.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.7it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.414      0.177      0.178      0.118

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;21/50      2.72G      1.092      1.502      1.075         77        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.7it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.32      0.211        0.2      0.135

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;22/50      2.72G      1.126       1.54      1.091         38        640: 100% ━━━━━━━━━━━━ 66/66 4.3it/s 15.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.2it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.243      0.202      0.174      0.122

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;23/50      2.72G      1.085      1.456      1.069         47        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.9it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.408      0.191      0.187      0.134

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;24/50      2.72G      1.086      1.439      1.072         52        640: 100% ━━━━━━━━━━━━ 66/66 4.7it/s 13.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.1it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.286       0.19      0.189      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;25/50      2.72G      1.042      1.385      1.052         42        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 15.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.5it/s 2.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.598      0.168       0.18      0.129

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;26/50      2.72G      1.082      1.405      1.067         30        640: 100% ━━━━━━━━━━━━ 66/66 4.8it/s 13.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.3it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.253      0.191      0.179      0.123

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;27/50      2.72G      1.075      1.362      1.059         54        640: 100% ━━━━━━━━━━━━ 66/66 4.7it/s 14.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.3it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.288        0.2      0.192      0.135

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;28/50      2.72G      1.038      1.338      1.051         47        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.5it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.316      0.211      0.187      0.129

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;29/50      2.72G      1.058       1.32      1.054         56        640: 100% ━━━━━━━━━━━━ 66/66 4.7it/s 14.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.3it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.301      0.173      0.203      0.146

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;30/50      2.72G      1.029      1.307      1.048         37        640: 100% ━━━━━━━━━━━━ 66/66 4.3it/s 15.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.6it/s 1.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.212      0.257       0.19      0.133

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;31/50      2.72G      1.024      1.248      1.051         46        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.3it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.259      0.245      0.196      0.139

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;32/50      2.72G     0.9735      1.218      1.029         41        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.0it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.295      0.212      0.197      0.141

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;33/50      2.72G      0.996      1.207      1.018         62        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 14.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.4it/s 1.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.201      0.258      0.187      0.132

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;34/50      2.72G      1.007      1.165      1.025         53        640: 100% ━━━━━━━━━━━━ 66/66 4.5it/s 14.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.7it/s 1.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.284      0.226       0.19      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;35/50      2.72G     0.9991      1.171       1.03         45        640: 100% ━━━━━━━━━━━━ 66/66 4.4it/s 15.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 6.0it/s 1.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.223      0.249      0.209       0.15

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;36/50      2.72G     0.9729      1.128      1.017         39        640: 100% ━━━━━━━━━━━━ 66/66 4.2it/s 15.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.0it/s 1.6s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.559      0.185      0.197       0.14

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;37/50      2.72G      0.985      1.118      1.011         52        640: 100% ━━━━━━━━━━━━ 66/66 4.6it/s 14.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.9it/s 2.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.283      0.221      0.185       0.13

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;38/50      2.72G     0.9522      1.078       1.01         67        640: 100% ━━━━━━━━━━━━ 66/66 4.8it/s 13.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.4it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.271      0.221      0.189      0.134

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;39/50      2.72G     0.9488      1.069      1.014         53        640: 100% ━━━━━━━━━━━━ 66/66 4.7it/s 14.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.3it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.269      0.212      0.191      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;40/50      2.72G     0.9466      1.045     0.9948         63        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.4it/s 2.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.268      0.206      0.184      0.128

Closing dataloader mosaic

**albumentations:** Blur(p=0.01, blur\_limit=(3, 7)), MedianBlur(p=0.01, blur\_limit=(3, 7)), ToGray(p=0.01, method='weighted\_average', num\_output\_channels=3), CLAHE(p=0.01, clip\_limit=(1.0, 4.0), tile\_grid\_size=(8, 8))

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;41/50      2.72G     0.8921      1.052     0.9588         46        640: 100% ━━━━━━━━━━━━ 66/66 4.2it/s 15.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 5.8it/s 1.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823       0.19      0.266      0.171      0.122

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;42/50      2.72G     0.8821     0.9609     0.9586         28        640: 100% ━━━━━━━━━━━━ 66/66 4.9it/s 13.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.8it/s 1.7s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.273       0.22      0.194      0.144

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;43/50      2.72G     0.8592     0.9368     0.9404         44        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.3it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.323       0.22      0.194      0.143

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;44/50      2.72G     0.8649     0.9398     0.9438         34        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.0it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.248      0.247      0.193      0.138

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;45/50      2.72G     0.8394     0.8999     0.9459         27        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.3it/s 1.8s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.258      0.239      0.203      0.146

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;46/50      2.72G     0.8252     0.8698     0.9379         21        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.1s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.0it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.274      0.228      0.197      0.146

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;47/50      2.72G     0.8252     0.8475     0.9351         20        640: 100% ━━━━━━━━━━━━ 66/66 4.9it/s 13.5s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.1it/s 1.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.216      0.264      0.193      0.143

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;48/50      2.72G     0.8172     0.8321      0.928         18        640: 100% ━━━━━━━━━━━━ 66/66 5.1it/s 12.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.3it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.281      0.232      0.193      0.143

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;49/50      2.72G     0.8172     0.7988      0.921         21        640: 100% ━━━━━━━━━━━━ 66/66 5.1it/s 12.9s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.5it/s 2.3s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.241      0.247      0.191      0.142

&nbsp;

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Epoch    GPU\_mem   box\_loss   cls\_loss   dfl\_loss  Instances       Size

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;50/50      2.72G     0.8321     0.7857     0.9249         33        640: 100% ━━━━━━━━━━━━ 66/66 5.0it/s 13.2s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.9it/s 2.0s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.275       0.23      0.193      0.143

**EarlyStopping:** Training stopped early as no improvement observed in last 15 epochs. Best results observed at epoch 35, best model saved as best.pt.

To update EarlyStopping(patience=15) pass a new patience value, i.e. \`patience=300\` or use \`patience=0\` to disable EarlyStopping.

&nbsp;

50 epochs completed in 0.233 hours.

Optimizer stripped from /content/drive/MyDrive/litterlens/runs/yolov8n/weights/last.pt, 6.5MB

Optimizer stripped from /content/drive/MyDrive/litterlens/runs/yolov8n/weights/best.pt, 6.5MB

&nbsp;

Validating /content/drive/MyDrive/litterlens/runs/yolov8n/weights/best.pt...

Ultralytics 8.4.227 🚀 Python-3.13.16 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)

Model summary (fused): 73 layers, 3,133,679 parameters, 0 gradients, 8.6 GFLOPs

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 3.3it/s 2.4s

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;all        225        823      0.222      0.249      0.209       0.15

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;plastic        174        403      0.361      0.531      0.432      0.306

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;paper         44         59      0.152      0.271      0.236      0.185

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;metal         41         92      0.405      0.359      0.298      0.223

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;glass         13         15          0          0     0.0233    0.00808

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;other         85        254      0.191     0.0827     0.0585     0.0279

Speed: 0.3ms preprocess, 2.3ms inference, 0.0ms loss, 2.7ms postprocess per image

Results saved to **/content/drive/MyDrive/litterlens/runs/yolov8n**

\[yolov8n\] best weights: /content/drive/MyDrive/litterlens/runs/yolov8n/weights/best.pt

&nbsp;

&nbsp;