# تلاوات سودانية آية بآية / Sudanese reciters, ayah by ayah

ثلاث تلاوات مرتّلة كاملة (114 سورة) مقصوصة إلى ملف mp3 لكل آية، مع ملفات توقيت.
Three complete recitations (114 suras) cut into one mp3 per ayah, with timing files.

| id | القارئ | Reciter | Source |
|---|---|---|---|
| `hajali` | محمد عثمان حاج علي | Muhammad Othman Haj Ali | archive.org `z250926_1526xxxs` |
| `taher` | أحمد محمد طاهر | Ahmed Muhammad Taher | archive.org `z_201904zzzzzzzzzzzzzzz15` |
| `halim` | عبدالحليم حسين | Abdulhaleem Hussain | archive.org `Abdualhaleem-Hussain` |

وقفٌ لوجه الله. **مجانية فقط، لا تُباع ولا تدخل في تطبيق مدفوع.** انظر [LICENSE-AUDIO.md](LICENSE-AUDIO.md).
A charitable endowment (waqf). **Free use only: not for sale, not for paid apps.**

## What is here
- **Audio** — in [Releases](https://github.com/Dafa-Alla/sudanese-reciters-ayah-by-ayah/releases): two zips per reciter, `<id>-suras-001-0NN.zip` and `<id>-suras-0NN-114.zip` (6348 files per reciter in total: 6236 ayat + 112 basmalas; unzip both into the same folder). Names: `SSSAAA.mp3` (sura, ayah, 3 digits each), basmala = `SSS000.mp3`. 22.05 kHz stereo, 64 kbps. Checksums in `SHA256SUMS`.
- **`timings/<id>.json`** — start/end (seconds) of every ayah inside the full-sura recording on archive.org (file md5 included, so the offsets are reproducible), plus `joined_to_next`.
- **`tools/`** — the Python scripts used (MIT): download, align, cut, verify. They need `ffmpeg`, `numpy`, and two env vars: `QURAN_TEXT` (Hafs text, one ayah per line) and `QURAN_LAYOUT` (sura layout json). The Quran text is not bundled.

## `joined_to_next`
Ayat listed there are recited with no pause before the next one (quiet gap under 300 ms). The cut is made anyway; an app may play them as one passage.

## Quality notes
- Each cut was placed in a silence and checked by speech alignment, then by listening at the doubtful places. Where a reciter repeats words or an echo sits on the boundary, the cut was left where it does not clip a letter or a madd.
- Taher, sura 42: every copy found online stops at ayah 23; the full recording was taken from YouTube (same recording, correlation 0.997).
- Mistakes are possible. Please open an issue with sura:ayah and reciter.

## Keywords / كلمات مفتاحية
- **EN:** Quran audio per ayah, verse-by-verse Quran recitation, ayah timestamps, Sudanese qari, Quran audio dataset, free Quran recitation for apps, ayah-by-ayah mp3, tajweed recitation, Hafs.
- **AR:** تلاوة آية آية، تلاوات سودانية، قراء السودان، تقطيع القرآن، ملفات صوتية للآيات، توقيت الآيات، تلاوة مرتلة، رواية حفص.
- **Reciters / القرّاء:** محمد عثمان حاج علي (Muhammad Othman Haj Ali, Hajj Ali) · أحمد محمد طاهر (Ahmed Muhammad Taher) · عبدالحليم حسين (Abdulhaleem Hussain, Abdelhalim Hussein).
