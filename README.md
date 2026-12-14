# Tiny-Voca-UZ

O‘zbek tili uchun ko‘p ovozli (20 speaker) TTS model. Hajmi 8 million parametr, chiqishi 24 kHz.
CPU'da ishlaydi va ONNX'ga eksport qilinadi.

Asos — [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0): FastSpeech 2 uslubidagi transformer va
source-filter synthesizer. Synthesizer pulse train va shovqinni cepstral filtrlar bilan shakllantiradi, alohida
neural vocoder yo‘q. Pipeline upstream'dan to‘liq olingan: prepare → annotate → train → evaluate → export.
O‘zgarganlari: o‘zbek frontend, kengroq model, Sidon dataseti va buzz o‘lchovlari.

> **Holat.** Kod tayyor va CPU'da end-to-end tekshirilgan (`scripts/run_pipeline.sh smoke`: dataset → ONNX).
> To‘liq training hali o‘tkazilmagan: u GPU'da bajariladi, qo‘llanma — [docs/training.md](docs/training.md).

## Model: 8,018,091 parametr

Upstream tuzilmasi saqlangan: 4 / 2 / 5 transformer blok, RoPE va depthwise conv. Faqat kenglik oshirilgan,
chunki o‘zbek fonetikasi va 20 ta ovoz inglizcha 2 ovozdan ko‘proq sig‘im talab qiladi.

| | Upstream (EN) | **Tiny-Voca-UZ** |
|---|---:|---:|
| channels / heads (head width) | 192 / 4 (48) | **256 / 4 (64)** |
| feedforward | 640 | **864** |
| speakers / urg‘u darajalari | 2 / 3 | **20 / 2** |
| Embeddings | 16,704 | 24,832 |
| Text encoder | 1,588,864 | 2,839,424 |
| Duration predictor | 123,906 | 148,482 |
| Frame transformer A + prosody head | 795,971 | 1,421,763 |
| Frame transformer B | 1,985,984 | 3,549,152 |
| Source-filter head | 25,862 | 34,438 |
| **Jami** | **4,537,291** | **8,018,091** |

FP32 og‘irliklar 32 MB, FP16 16 MB. Faqat training'da ishlatiladigan qismlar (MPD + MRD discriminator'lar,
yordamchi mel head) 2.7M parametr; ular inference'ga kirmaydi. Hisob: `python -m tiny_voca_uz.inspect`.

## Dataset: `mrmuminov/uzbek_voice_sidon_48k`

29,523 clip, 32.9 soat, 20 speaker (12 erkak, 8 ayol), 48 kHz FLAC. Revision `configs/sidon/revision` da
qotirilgan. Speaker statistikasi: [docs/dataset.md](docs/dataset.md); frontend qamrovi:
[docs/frontend_coverage.md](docs/frontend_coverage.md) (28,419 ta noyob matn, o‘qib bo‘lmaydigan belgi 0).

- **Split** (`configs/sidon/splits.json`): matn bo‘yicha ajratilgan. Bir xil gap ikki split'ga tushmaydi.
  Har bir speaker'dan ~2% validation va ~2% test, kamida 5 tadan: 28,281 / 622 / 620.
- **Resample**: 48 → 24 kHz, soxr VHQ.
- **Pitch diapazoni** (`configs/sidon/f0.json`): har bir speaker uchun alohida, 40 clip'ning pyin statistikasidan
  olingan. Pastki chegara oktava-past xatolarni chiqarib tashlaydi (spk03 va spk08'da p5 aynan shunday xato edi).

Eslatma: dataset kartasida litsenziya ko‘rsatilmagan, audio matnga mosligi alohida tekshirilmagan.

## Buzz'ga qarshi

Source-filter modelda g‘uvillash va metall ovozning manbalari:
- jarangsiz undoshda pulse train ishlab qolishi;
- pitch'ning oktava xatolari;
- yuqori chastotada harmonikaning ortiqcha bo‘lishi.

Ko‘rilgan choralar:

1. **To‘g‘ri voicing ma'lumoti.** pyin oynasi kamida 4 ta pitch davrini sig‘diradi. Diapazon har bir speaker
   uchun alohida. Natijada 90 Hz erkak ovozida unlilarning voiced ulushi 0.63 dan ~0.8 ga ko‘tarildi, oktava
   sakrashlari qo‘shilmadi.
2. **Aniq alignment.** wav2vec2 recognizer o‘zbekcha `a`/`o`/`x` ni eSpeak label'lari bilan boshqacha "eshitadi".
   Shuning uchun har bir fonema yaqin label'lar sinfi sifatida baholanadi (`align.ALIGNER_LABEL_CLASSES`).
   Qabul qilingan clip'lar 2/48 dan 44/48 ga oshdi; 4 ta speaker'da tekshirilganda 62/64.
3. **Training'da GAN.** 8000-qadamdan MPD + MRD discriminator'lar qo‘shiladi (upstream retsepti).
4. **O‘lchov.** `evaluate` har bir namunada uchta buzz metrikasini (`buzz.py`) generatsiya va yozuv uchun
   alohida hisoblaydi:
   - jarangsiz undosh frame'laridagi davriylik;
   - unlilarda 4–11 kHz spectral flatness;
   - unlilarda 2–8 kHz cepstral peak prominence.

   Haqiqiy yozuvlarda davriylik ~0.64. 60 qadam o‘qitilgan modelda 0.99, ya’ni buzz bor. Maqsad — yozuv
   qiymatiga yaqinlashish.

## Ishga tushirish

```bash
pip install -e ".[prepare,annotate,evaluate,export]"
scripts/run_pipeline.sh smoke     # bir necha clip bilan butun pipeline (CPU'da ~4 daqiqa)
scripts/run_pipeline.sh all       # to‘liq: download → … → export (GPU)
```

Batafsil (VRAM, vaqt, qadamlar): [docs/training.md](docs/training.md).

Inference:

```bash
PYTHONPATH=src python -m tiny_voca_uz.infer --checkpoint runs/main/inference.pt --voice spk04 \
    --text "Assalomu alaykum! Bugun havo juda yaxshi." --output salom.wav
```

Testlar:

```bash
PYTHONPATH=src:tests python -m unittest discover -s tests
```

## O‘zbek frontend

```bash
PYTHONPATH=src python -m tiny_voca_uz.frontend "2026-yil 22-noyabr soat 10:30 da 15% chegirma."
```

**Normalizer** (qadamlar shu tartibda bajariladi):
1. Unicode tozalash:
   - Kirill → Lotin;
   - apostroflar: `oʻ gʻ` → U+02BB, tutuq belgisi → U+02BC;
   - ko‘rinmas belgilar (soft hyphen, zero-width) olib tashlanadi;
   - `−` va `‑` → `-`.
2. Raqamlar:
   - sana va vaqt;
   - tartib son (`N-so‘z`), oraliq (`10-15`);
   - foiz, valyuta, birliklar;
   - kasr, ishora, minglik guruhlar, rim raqamlari.
3. Qisqartmalar va akronimlar:
   - harfma-harf o‘qiladi va qo‘shimchasi saqlanadi (`AQShda` → "a qe sheda");
   - talaffuz qilsa bo‘ladiganlari so‘z sifatida o‘qiladi (`TASS` → "tass").
4. Belgilar, kichik harf, bo‘shliqlar.

**Phonemizer**: 35 fonema.
- Digraflar: `sh ch ng gʻ oʻ`.
- `x` → χ, `j` → dʒ.
- `a` → ɑ q/gʻ/x yonida, boshqa joyda æ.
- So‘z oxiridagi b/d/g jarangsizlanadi.
- Urg‘u oxirgi bo‘g‘inga tushadi, istisnolar `lexicon.STRESS` da.

Hozircha yo‘q:
- qo‘shimchaga bog‘liq urg‘u;
- `i` reduksiyasi.

## Litsenziya

Apache-2.0. Upstream attribution — `NOTICE`.
