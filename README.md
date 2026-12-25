# Snowman-dance

python Snowfall.py --windowed --time 7.2 --once
```

The girl's turn runs from 7.32 to 8.66 seconds. The boy's turn runs from 9.08 to 10.47 seconds. The `--time` option accepts values from 0 through 14.9 seconds.

## Save a still image

Install Pillow only if you want to save a portrait PNG. This command captures the girl's turn without opening a window.

```sh
python -m pip install Pillow
python Snowfall.py --preview spin.png --time 8.1
```

The image is saved in the current folder at 1080 × 1920. Omitting `--time` in preview mode also selects 8.1 seconds. The script provides interactive playback and still-image export. The MP4 videos were encoded separately.

## Customize the scene

Open `Snowfall.py` in a text editor. Save a copy before experimenting, then restart the player to see your changes.

| Setting | What it changes |
| --- | --- |
| `COLS` | Character density. Lower it from 92 for larger, fewer characters. The player calculates the row count from the font proportions. |
| `FOCUS_BLUR` | Softness of the dancers. Try 1.0 for sharper edges. Keep the value above zero. |
| `SKY_SHOW` | Firework timing, position, spread, colors, and burst style. Styles are `bloom`, `ring`, and `willow`. |
| `KEYS` | Timed positions for both dancers' heads, hips, feet, and joined hands. Keep the rows in chronological order. |
| `SEED` | Reproducible patterns for snow, lights, and sparks. Change it for a different arrangement. |

NumPy draws the scene at twice the character resolution on each axis, then averages the samples and maps brightness and color to ASCII glyphs. Tkinter displays the result. The wider view extends the same street beyond the portrait frame. The script calculates each pose and particle position from playback time, so seeking back to a moment reproduces it.

## Troubleshooting

- **Missing NumPy or Pillow** — Install the missing package with the same Python interpreter you use to run the script.
- **Missing Tkinter** — Run `python -m tkinter` to check Tk support. If it fails, install the Tk component for your Python distribution. On Debian or Ubuntu, the package is `python3-tk`.
- **Choppy playback** — Try `--windowed`, reduce `COLS`, or watch one of the rendered videos. The player targets 30 fps and can skip frames to keep the dance on time.
- **No graphical display** — Use `--preview` with Pillow to render a still without Tkinter.

The Windows build was tested with Python 3.12.14, NumPy 2.3.5, Tk 8.6, and Pillow 13.0.0.
