# Training qo‘llanmasi (GPU)

Bu hujjat Tiny-Voca-UZ'ni `mrmuminov/uzbek_voice_sidon_48k` datasetida noldan o‘qitish tartibini beradi.
Hamma qadamlar `scripts/run_pipeline.sh` ichida jamlangan. Har bir qadamni alohida ishga tushirish mumkin, va
qayta ishga tushirilganda tugagan ish o‘tkazib yuboriladi.

## 1. Talablar

| | Minimal | Tavsiya |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM | 16–24 GB VRAM |
| RAM | 16 GB (`--no-preload` bilan) | 32 GB |
| Disk | ~30 GB | 50 GB |
| Python | 3.10+ | 3.11–3.13 |

Disk taqsimoti:

| Nima | Hajmi |
|---|---:|
| Dataset (parquet) | 5.1 GB |
| Feature'lar (24 kHz wave + mel + prosody) | ~13 GB |
| Aligner modeli | 1.2 GB |
| Whisper large-v3 | ~3 GB |
| Checkpoint'lar | bir necha GB |

```bash
git clone https://github.com/mrmuminov/tiny-voca-1m && cd tiny-voca-1m
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124   # CUDA versiyangizga mos
pip install -e ".[prepare,annotate,evaluate,export]"
```

`torchaudio` majburiy emas. U bo‘lsa, alignment uning C++ dagi `forced_align` funksiyasi bilan tezroq ishlaydi,
bo‘lmasa numpy'dagi Viterbi ishlatiladi.

## 2. Avval smoke test

Bir necha daqiqa oladi va o‘rnatish to‘g‘riligini tekshiradi. Birinchi shard (~470 MB) va aligner yuklanadi,
48 ta clip bilan butun zanjir o‘tadi: split → f0 → prepare → annotate → 60 qadam train → evaluate → ONNX.

```bash
DEVICE=cuda scripts/run_pipeline.sh smoke
```

Oxirida `==> smoke test passed` chiqishi kerak. Bu sifatni emas, faqat pipeline sinmasligini tekshiradi.

## 3. To‘liq pipeline

```bash
DEVICE=cuda scripts/run_pipeline.sh all
```

yoki qadamma-qadam:

| Qadam | Nima qiladi | Taxminiy vaqt |
|---|---|---|
| `download` | `configs/sidon/revision` dagi dataset revision'ini va aligner'ni yuklaydi | tarmoqqa bog‘liq |
| `splits` | `data/splits.json` yaratadi (`configs/sidon/splits.json` bilan bir xil bo‘lishi kerak) | 1 daqiqa |
| `inspect` | speaker statistikasi va `data/f0.json` (pitch diapazonlari) | ~4 daqiqa |
| `coverage` | barcha matnlarni frontend'dan o‘tkazadi, noma'lum belgilar yo‘qligini tekshiradi | 1 daqiqa |
| `prepare` | 48→24 kHz, mel, pitch (pyin), energiya | ~3.5 CPU-soat (8 yadroda ~30 daqiqa) |
| `annotate` | wav2vec2 CTC bilan fonema davomiyliklari va QC | GPU'da ~0.5–1 soat |
| `train` | 104,000 qadam, GAN 8,000-qadamdan | pastga qarang |
| `evaluate` | Whisper WER va buzz metrikalari | ~0.5 soat |
| `export` | ONNX va uning PyTorch bilan solishtiruvi | bir necha daqiqa |

Sozlamalar muhit o‘zgaruvchilari orqali beriladi:

| O‘zgaruvchi | Default | Izoh |
|---|---|---|
| `DATA` | `data` | hamma narsa shu papkaga yoziladi |
| `DEVICE` | `cuda` | |
| `WORKERS` | yadrolar soni | `prepare` uchun jarayonlar |
| `BATCH_FRAMES` | 9000 | batch'dagi padding bilan frame'lar (1 frame = 10.7 ms) |
| `STEPS` / `GAN_START` | 104000 / 8000 | upstream retsepti |
| `RUN` | `data/runs/main` | training papkasi |
| `EXTRA_TRAIN_ARGS` | | masalan `--no-preload --max-seconds 36000` |

### VRAM bo‘yicha `BATCH_FRAMES`

Training FP32 va TF32 da ishlaydi (mixed precision yo‘q). Quyidagilar boshlang‘ich qiymatlar, o‘lchanmagan.
Out-of-memory bo‘lsa, qiymatni 25% kamaytiring.

| VRAM | `BATCH_FRAMES` |
|---|---:|
| 24 GB (RTX 3090/4090) | 9000 (upstream) |
| 16 GB | 7000 |
| 12 GB | 5000 |
| 8 GB | 3500–4000 |

Kichikroq batch shovqinliroq gradient beradi. 8 GB da `STEPS` ni 130,000 gacha oshirish mumkin, lekin buni
validation metrikalari bilan tekshiring.

### Training vaqti

Upstream 4.5M model 104k qadamni bitta RTX 4090 da 7.7 soatda o‘tagan. 8M model taxminan 1.5 baravar sekinroq
bo‘lishi kutiladi: 4090 da ~11–13 soat, 12 GB'li o‘rta GPU'da 1.5–2 sutka. Bu taxmin, o‘lchov emas.
Haqiqiy tezlikni birinchi yuz qadamdan keyin ko‘ring:

```bash
tail -1 data/runs/main/metrics.jsonl | python -c "import json,sys; m=json.load(sys.stdin); print(m['step'], m['steps_per_second'])"
```

### To‘xtatish va davom ettirish

- Xavfsiz to‘xtatish: `EXTRA_TRAIN_ARGS="--stop-file /tmp/stop"` bilan ishga tushiring, keyin `touch /tmp/stop`
  qiling. Checkpoint saqlanadi va jarayon chiqadi.
- `EXTRA_TRAIN_ARGS="--max-seconds 36000"` bilan run 10 soatdan keyin o‘zi to‘xtaydi.
- `scripts/run_pipeline.sh train` ni qayta ishga tushirsangiz, `last.pt` dan aynan o‘sha joydan davom etadi.
  Retsept (`STEPS`, `BATCH_FRAMES` …) o‘zgarmagan bo‘lishi kerak.

## 4. Nimani kuzatish kerak

`metrics.jsonl` (har `--log-every` qadamda; `validation_*` maydonlari faqat checkpoint saqlangan qadamlarda bo‘ladi):
- `validation_predicted_mel` va `validation_predicted_stft` kamayib borishi kerak;
- `validation_voicing_accuracy` > 0.9;
- `validation_pitch_error_semitones` < 2.

8,000-qadamdan keyin `discriminator`, `adversarial` va `feature_matching` paydo bo‘ladi. `gan_scale` 3,000 qadam
davomida 0 dan ko‘tariladi.

Evaluation (`scripts/run_pipeline.sh evaluate`, `report.json` → `summary`):

| Metrika | Ma'nosi | Yaxshi natija |
|---|---|---|
| `generated_wer` vs `reference_wer` | Whisper large-v3 o‘zbekcha; yozuvning o‘z WER'i ham beriladi | generated ≈ reference |
| `generated_unvoiced_periodicity` | jarangsiz undoshlarda davriylik; buzz'ning asosiy belgisi | yozuvga yaqin (spk00 yozuvlarida ~0.64); 0.9+ — buzz |
| `generated_vowel_hf_flatness` | unlilarda 4–11 kHz shovqinlilik | yozuvga yaqin (spk00 yozuvlarida ~0.28) |
| `generated_vowel_hf_cpp` | unlilarda 2–8 kHz harmonikaning kuchi | yozuvdan ancha yuqori bo‘lsa — metall ovoz |
| `generated_voiced_fraction` | voiced frame'lar ulushi | yozuvga yaqin |

Whisper o‘zbek tilida mukammal emas, shuning uchun WER'ni faqat `reference_wer` bilan solishtirib baholang.
Buzz'ni har bir checkpoint'da kuzating: GAN boshlangach `unvoiced_periodicity` pasayishi kerak.

Evaluate oraliq checkpoint'larda ham ishlaydi. Training `inference.pt` ni har saqlashda yangilaydi, shuning
uchun `scripts/run_pipeline.sh evaluate` ni training davomida ham ishga tushirish mumkin.

## 5. Natijadan foydalanish

```bash
PYTHONPATH=src python -m tiny_voca_uz.infer --checkpoint data/runs/main/inference.pt --voice spk04 \
    --text "Assalomu alaykum! Bugun havo juda yaxshi." --output salom.wav
```

`scripts/run_pipeline.sh export` quyidagilarni yozadi:
- `tiny-voca-uz.onnx` — reliz;
- `check-exact.onnx` — PyTorch bilan namunama-namuna solishtirish uchun;
- `onnx-check/` — wav fayllar va tezlik.

## Muammolar

- **HF yuklash xet backend'da to‘xtab qolsa:** `HF_HUB_DISABLE_XET=1 scripts/run_pipeline.sh download`.
- **`annotate` ko‘p clip'ni rad etsa:** sabablari `data/annotations/summary.json` → `rejection_reasons` da.
  - `vowels_not_voiced` — pitch diapazoni speaker'ga mos emas (`data/f0.json` ni tekshiring).
  - `weak_alignment` — matn audio bilan mos emas.

  Shard 0 da 48 tadan 44 tasi, 4 speaker namunasida 64 tadan 62 tasi qabul qilingan edi.
- **CUDA OOM:** `BATCH_FRAMES` ni kamaytiring. RAM yetmasa `EXTRA_TRAIN_ARGS=--no-preload` qo‘shing.
- **Frontend o‘zgarsa** (normalizer yoki lug‘at): annotatsiya fingerprint'i o‘zgaradi. `data/annotations` ni
  yangi papkaga qayta yarating, `prepare` ni qayta ishlatish shart emas.
