# Maketa YOLOv8n – toy cars & small figures

Detects **metal toy cars** (`toy_car`, id 0) and **small plastic figures** (`figure`, id 1)
on the model street and tells the smart street lights which zone is occupied.

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Pipeline
| Step | Command | What it does |
|---|---|---|
| 1 | `python capture_images.py --camera 0` | Photograph your own cars/figures from all angles (aim for 300+) |
| 2 | `python autolabel.py` | Draws first-guess boxes with a big pretrained YOLO |
| 2b | `labelImg data/raw data/classes.txt` | **Fix** the boxes by hand (YOLO format) |
| 3 | `export ROBOFLOW_API_KEY=...` then `python download_datasets.py` | Optional: extra public toy-car / toy-human images |
| 4 | `python prepare_dataset.py` | Merges everything into 2 classes, splits train/val/test |
| 5 | `python train.py` | Trains YOLOv8n, tests it, exports ONNX + NCNN |
| 6 | `python detect.py --source 0 --serial COM3` | Live detection → zone messages to the lights |

## Tips that matter most
- **Your own photos beat internet photos.** Same camera, height, lighting and street surface as the final setup. Internet datasets are only used for training, never for scoring.
- **All angles:** rotate each car in ~8 steps, shoot from the lamp-pole height and from lower angles, with 1 and with many objects, partly hidden ones, day and "night" lighting.
- Add ~10% **empty-street** photos (empty .txt label) to cut false alarms.
- Figures look tiny? Train and detect with `--imgsz 960`, or move the camera closer.
- No GPU: `python train.py --device cpu --epochs 60` works, or upload the folder to Google Colab (free GPU).
- Raspberry Pi: use the exported `best_ncnn_model` folder: `python detect.py --weights runs/maketa/yolov8n_toys/weights/best_ncnn_model`.
