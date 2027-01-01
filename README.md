# Project Sesh

*sẖꜣw* (sesh) is Egyptian for "scribe". Project Sesh reads Egyptian hieroglyphs, from a photo or from typed Gardiner codes, and shows you where to check its work.

1. You mark the lines on a photo. A finder draws a box around every sign, and a second model names it.
2. A Transformer, trained from scratch, turns the signs into transliteration.
3. A fine-tuned ByT5 model translates the transliteration into English.
4. An error detector marks the words that are most likely wrong.

The output is a draft. On texts kept out of training, 77.0% of the words were read correctly. Names, titles and poetry are weaker.

## Run it

You need Docker, and for a graphics card the NVIDIA Container Toolkit. The models are not in this repo (1.5 GB, and their data licences are still being settled), so copy them first.

```bash
git clone git@github.com:YOUR_NAME/project-sesh.git
cd project-sesh
./get_models.sh /path/to/release/app      # or user@machine:/path/to/release/app
./run.sh
```

Open http://localhost:8000. Use `PORT=8001 ./run.sh` for another port, `CPU=1 ./run.sh` without a graphics card, and `./run.sh stop` to stop.

On a remote machine, forward the port first: `ssh -L 8000:localhost:8000 user@machine`.

Without Docker, use `./run.sh plain`. It needs [uv](https://docs.astral.sh/uv/), or your own Python that has the packages in `pyproject.toml`: `PYTHON=/path/to/python ./run.sh plain`.

Keep about 15 GB of disk space free for the first Docker build. Most of it is PyTorch.

## What is where

| Folder | What it holds | In git |
|---|---|---|
| `app/` | the server, the page, and the word and sign lists | yes |
| `training/` | the scripts that made the models and the lists, kept as a record. They need the original data and do not run from here as they are | yes |
| `models/` | the trained models | no |
| `data/` | your photos, your work and your corrections | no |

To keep a copy of your work, copy `data/`.

## Safety

The app has no login. It is only open to the computer it runs on. Do not open it to a network or the internet as it is: everybody could see, change and delete your work.

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| Ramses transliteration corpus | transliteration | CC BY-NC-SA |
| Thesaurus Linguae Aegyptiae | both text models, word lists, example sentences | CC BY-SA 4.0 |
| Unas pyramid photos (GlyphReader) | sign naming | non-commercial |
| Stelae photos (Fuentes-Ferrer et al., 2025) | sign naming | **none stated, permission needed** |
| MMM sign pictures | sign naming | CC BY-SA 4.0 |
| MEH annotated pages | sign finding and naming | CC BY-SA 4.0 |
| Noto Sans Egyptian Hieroglyphs | the sign font | SIL Open Font License |

Keep this repo private until the permissions are settled. There is no licence for the code yet.

Svar Patel, EXA Lab, UMass Lowell
