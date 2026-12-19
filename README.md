# Паметни улични светилки (Smart Street Lights)

**Изработиле:** Теа Зарева, Никола Димов

Улично осветлување што свети силно само кога некој поминува. Камера со дотрениран **YOLOv8n** препознава возила и пешаци на макета, **Arduino** ја менува јачината на LED светилките, а **Random Forest** модел открива дефекти на светилките.

- **Празна улица:** 20 %
- **Пешак:** 70 % (светилката над него + следната)
- **Возило:** 100 % (светилката над него + светилките напред)

**Демо страница со видеа од макетата:** https://claude.ai/artifact/Eu7ebN8LhEPAhhKHoGc5Xj

**Линк до презентацијата заедно со симулација** https://claude.ai/artifact/RLYd5GTcMmuzM2icgtJfpy 

## Структура

| Папка / датотека | Што содржи |
|---|---|
| `maketa_yolo/` | Сè за YOLO моделот: сликање, обележување, подготовка на податоци, тренирање и детекција |
| `maketa_yolo/runs/maketa/yolov8n_toys/weights/best.pt` | **Нашиот трениран модел** (класи `toy_car` и `figure`) |
| `maketa_yolo/runs/maketa/yolov8n_toys/yolo_svetilki.py` | Програма за демото на макетата: камера → YOLO → Arduino, со копчиња за калибрација и дефект |
| `maketa_yolo/runs/maketa/yolov8n_toys/results.*`, `confusion_matrix.png`, `val_batch0_pred.jpg` | Резултати од тренирањето |
| `main_camera.py` | Целосна верзија: камера → YOLO → светилки → Arduino + LoRa + дефекти + потрошувачка |
| `virtual_maketa.py` | Виртуелна макета: истата логика без камера и без хардвер |
| `light_logic.py` | Правилата за јачината на светилките |
| `fault_model.py`, `fault_model.pkl` | Random Forest за 5 типа дефекти, трениран на симулирани мерења |
| `lora_sim.py` | Симулација на LoRaWAN комуникацијата |
| `energy_graphs.py` | Симулација на цела ноќ и графици за заштедата |
| `arduino/` | Arduino кодови: `smart_street` (MEGA, 8 светилки), `ulicno_osvetluvanje` и `ulicno_osvetluvanje2` (Uno, со црвена LED за дефект) |
| `website/` | Страницата на проектот со видеата |
| `docs/` | Технички опис на макетата, компонентите и LoRaWAN, и графиците |

## Стартување

```bash
pip install -r requirements.txt
```

**Без хардвер (најбрзо за проба):**
```bash
python virtual_maketa.py
```

**Демо со камера и Arduino:**
1. Прикачете го кодот од `arduino/` на Arduino преку Arduino IDE.
2. Стартувајте ја детекцијата (сменете го портот во вашиот, на пр. `COM3`):
```bash
cd maketa_yolo/runs/maketa/yolov8n_toys
python yolo_svetilki.py --port COM4
```

**Повторно тренирање на YOLO:** чекорите се во `maketa_yolo/README.md` (`capture_images.py` → `autolabel.py` → `prepare_dataset.py` → `train.py`).

**Модел за дефекти и графици:**
```bash
python fault_model.py      # тренира Random Forest -> fault_model.pkl
python energy_graphs.py    # прави graf_motorni_vozila.png и graf_peshaci.png
```

## Првични резултати

**YOLOv8n** (дотрениран од COCO за 2 класи, 45 епохи, валидациско множество):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,65 | 0,56 | 0,58 | 0,31 |

**Заштеда на енергија** (симулација, 8 светилки × 100 W, 12 h ноќ):

| Сценарио | Стар систем | Паметен систем | Заштеда |
|---|---|---|---|
| Моторни возила | 9,60 kWh | 3,54 kWh | 63,1 % |
| Пешаци | 9,60 kWh | ~3,3 kWh | ~66 % |

![Заштеда кај моторни возила](docs/graf_motorni_vozila.png)

## Приватност

Снимките од камерите не се зачувуваат во меморија, нема препознавање на лица, луѓето се заматуваат на екранот, а кон мрежата се праќаат само бројки (ID на светилка + процент).

## Следни чекори

- Дотренирање на YOLO со повеќе слики за подобро препознавање, особено на малите фигурки
- Вистински сензори (INA219, NTC, LDR) за моделот за дефекти да учи на реални мерења
- Вистински LoRa модули (RFM95 / Heltec LoRa32) и гејтвеј
- Извршување на Raspberry Pi
