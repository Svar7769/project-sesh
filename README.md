# Project Sesh

Reads Egyptian hieroglyphs from photos or typed signs, translates them into English, and marks the words most likely to be wrong. *sẖꜣw* (sesh) is Egyptian for "scribe".

**How it works**

1. You mark the lines on a photo. One model finds the signs, and a second one names them.
2. A Transformer, trained from scratch, turns the signs into transliteration.
3. A fine-tuned ByT5 model translates that into English.
4. An error detector marks the words to check first.

The output is a draft. On texts kept out of training, 77.0% of the words were read correctly. Names, titles and poetry are weaker.

## Run it

You need about 8 GB of memory and 15 GB of free disk space. An NVIDIA card is faster, but not required.

1. Install [uv](https://docs.astral.sh/uv/) (easiest) or Docker.
2. Get the code:
   ```bash
   git clone git@github.com:Svar7769/project-sesh.git
   cd project-sesh
   ```
3. Get the models (1.4 GB, not on GitHub). Over SSH from a computer that has them:
   ```bash
   ./get_models.sh user@machine:Desktop/Projects/project-sesh/models
   ```
   Or copy the `models` folder into `project-sesh` yourself.
4. Start it:
   ```bash
   ./run.sh plain     # with uv
   ./run.sh           # or with Docker
   ```
5. Open http://localhost:8000.

| To do this | Use |
|---|---|
| Stop it | Ctrl+C, or `./run.sh stop` with Docker |
| Use another port | `PORT=8001 ./run.sh plain` |
| Not use the graphics card | `CPU=1 ./run.sh plain` |
| Use your own Python | `PYTHON=/path/to/python ./run.sh plain` |
| Open it from another computer | `ssh -L 8000:localhost:8000 user@machine` |

With Docker and an NVIDIA card, you also need the NVIDIA Container Toolkit. On Windows, use WSL.

## Folders

| Folder | What it holds | On GitHub |
|---|---|---|
| `app/` | the app, its word lists and example texts | yes |
| `training/` | the scripts that made the models, as a record. They need the original data to run | yes |
| `models/` | the trained models | no |
| `data/` | your photos, work and corrections. Copy it to keep a backup | no |

## Safety

There is no login. Do not open the app to a network or the internet: anyone could see, change and delete your work.

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| Ramses transliteration corpus | transliteration, texts in the app | CC BY-NC-SA |
| Thesaurus Linguae Aegyptiae | transliteration, translation, texts in the app | CC BY-SA 4.0 |
| Unas pyramid photos (GlyphReader) | naming signs | non-commercial |
| Stelae photos (Fuentes-Ferrer et al., 2025) | naming signs | none stated, permission needed |
| MMM sign pictures | naming signs | CC BY-SA 4.0 |
| MEH annotated pages | finding and naming signs | CC BY-SA 4.0 |
| Noto Sans Egyptian Hieroglyphs | sign font | SIL Open Font License |

For research, not for commercial use. The code has no licence yet.

Svar Patel, EXA Lab, UMass Lowell
