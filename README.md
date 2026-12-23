# ink-sticker

Turn the subject of a photo into a black-ink sticker with a paper edge, and leave the rest of the photo exactly as it was.
It runs on your Mac. There is no prompt to write and no photo is uploaded.

The look follows [@warmcorner.ai's carousel](https://www.instagram.com/p/DhDNR-yEROG/). Theirs is made with an image
model and a prompt; this one draws from the photo itself, so the person still looks like the person.

## What you need

- A Mac with macOS 14 or later.
- Apple's command line tools, for `swift`: `xcode-select --install`.
- Python 3.10, 3.11 or 3.12. The line model runs on onnxruntime, which has no build for the very newest Python;
  `setup.sh` tries each Python you have and says so if none works.

## Make one

1. **Get it.**

   ```sh
   git clone https://github.com/richard7ao/ink-sticker.git
   cd ink-sticker
   sh setup.sh
   ```

   `setup.sh` makes a Python environment in `.venv`, installs four packages (numpy, OpenCV, Pillow, onnxruntime) and
   downloads the line-drawing model (17 MB). It checks the model's sha256 and stops if the file isn't the expected one.

2. **Pick a photo.** 9:16, one clear subject, 1080 pixels wide or more. A person, a pet or a thing. If a face shows, let it be a third of
   the width or more, lit from the front, mouth closed: a small face gives the pen too little to draw, and teeth need rubbing out. Or use a back view. The tool never crops
   or stretches for you: it stops and tells you if the photo isn't 9:16.

3. **Run it.**

   ```sh
   .venv/bin/python manga_sticker.py make my-photo.jpg
   ```

   About a minute later there is a folder `my-photo-ink/` beside the photo:

   | File | What it is |
   | --- | --- |
   | `master.png` | the finished picture, 1440 x 2560, lossless |
   | `phone.jpg` | the same at 1080 x 1920, for posting |
   | `grid.jpg` | the 3:4 crop a profile grid shows |
   | `sticker.png` | the sticker alone, see-through around it |
   | `mask-used.png` | what was inked (white) |
   | `front-used.png` | what was kept in front of the sticker (white) |
   | `check.log` | the checks, one line each |

4. **Check the cut-out.** Your Mac finds the subject with Apple's Vision framework. Open `mask-used.png`. If it missed
   something or took too much, fix it one of two ways, then run again with a settings file (step 6):
   - paint the mask white where the ink should be, save it as `my-mask.png`, and add `"mask": "my-mask.png"`;
   - or name a box where things the person wears join the sticker (a clip-on microphone, a strap):
     `"worn": [[480, 860, 860, 958]]`; or draw round what it took by mistake (a chair's arm, a bag) and leave it out:
     `"leave_out": [[[0, 1318], [174, 1351], [174, 1440], [0, 1440]]]`.

5. **Keep something in front.** With a person in the photo, whatever they hold (a laptop, a cup) stays a photo in front of
   the ink: that is `"front": "auto"`, and it is on by default when you pass a bare photo. For a ledge or a table edge,
   give its corners: `"front_polygons": [[[0, 1500], [1080, 1500], [1080, 1920], [0, 1920]]]`. Or paint a mask and give
   its path as `"front"`.

6. **Settings.** Instead of a photo, pass a JSON file. Every position is in pixels of a 1080 x 1920 frame.

   ```sh
   .venv/bin/python manga_sticker.py make example/dog.json
   ```

   | Field | What it does |
   | --- | --- |
   | `photo`, `out` | the photo and the folder for the exports |
   | `mask`, `worn`, `leave_out`, `front`, `front_polygons` | steps 4 and 5 |
   | `ink.subject` | `"person"` or `"pet"` (fur and things); chosen for you if left out |
   | `ink.dot_pitch` | size of the dots on clothes (8; 5.6 is finer). It moves to the nearest size that sits on the pixel grid, so no tartan shows |
   | `ink.tones` | `2` lays two flat sheets of dots on cloth, as print manga does, in place of the photo's gradient |
   | `ink.no_black` | closed shapes of cloth that stay in dots: a shadow that reads as a drip |
   | `ink.cloth` | closed shapes that are cloth whatever their colour: grey or dark denim gets dots and folds, not hair strokes |
   | `ink.smooth` | takes grain and weave out of everything but the face before drawing, and keeps solid black for the folds (38 is a good start) |
   | `ink.edge` | width of the paper edge (15) |
   | `ink.detail` | boxes drawn a second time at full size: a hand on a prop, a pet's head |
   | `ink.erase` | closed shapes where nothing is drawn, like a rubber: stray marks on a white chest |
   | `ink.gaps` | lines along which no fur tone is drawn, to part a leg from a flank |
   | `title` | the carousel's title card: `at` (its top left corner) and `size` (`[780, 287]` is theirs; the width scales it), or `quad`, four corners to lay it on a screen or a sign; `over` lays it across the figure; the words are `tag`, `small`, `big`, `mark` (the word with yellow behind it) and `sub` |
   | `chips` | small labels: `text`, `left` or `right`, `top`, and `star` or `arrow` after the words |
   | `doodles` | `sun`, `heart`, `sparkle` or `ticks`, each with `x`, `y`, `size`, `rot` |
   | `keep_clear` | a box no word or doodle may touch, for a head Vision has no face for (a pet's) |
   | `private_box` | a box that must end up fully covered, such as a screen with someone else's page on it |

## A worked example: a face, a jumper and a big smile

`example/leaves.jpg` is a photo of a woman in a blue jumper under autumn trees
([Unsplash](https://unsplash.com/photos/girl-wearing-blue-crew-neck-sweater-standing-near-the-tree-during-daytime-6G2G6_rq-B0), free to use and change).

```sh
.venv/bin/python manga_sticker.py make example/leaves.jpg        # everything automatic
```

Open `example/leaves-ink/phone.jpg`. The cut-out is right and so are her eyes, but the jumper is ragged, because its shadows were taken
for hair, and the smile has a line round every tooth. `example/leaves.json` draws a shape round the jumper, takes the wool's grain out,
lays two flat tones of dots on it, rubs out the teeth, and keeps the black out of four places where a shadow read as a drip:

```json
{
 "photo": "example/leaves.jpg",
 "out": "example/leaves-fixed",
 "front": "auto",
 "ink": {
  "smooth": 38,
  "black": 0.17,
  "tones": 2,
  "cloth": [[[0, 380], [545, 380], [440, 640], [440, 1085], [860, 1335], [1080, 1420], [1080, 1920], [0, 1920]]],
  "erase": [[[592, 972], [625, 976], [660, 978], [700, 974], [726, 972], [712, 994], [662, 1004], [612, 996]], [[608, 954], [653, 952], [652, 959], [677, 968], [678, 978], [670, 977], [637, 973], [623, 972], [608, 971]], [[593, 1000], [607, 1004], [617, 1011], [643, 1015], [660, 1014], [677, 1011], [697, 1006], [707, 1006], [701, 1016], [684, 1025], [670, 1040], [637, 1043], [615, 1038], [610, 1027], [598, 1013]]],
  "no_black": [[[0, 640], [85, 640], [95, 900], [112, 1290], [165, 1430], [165, 1920], [0, 1920]], [[470, 1140], [590, 1140], [590, 1500], [470, 1500]], [[985, 1410], [1080, 1410], [1080, 1920], [500, 1920], [500, 1850], [985, 1850]], [[245, 915], [285, 915], [285, 980], [245, 980]]]
 }
}
```

```sh
.venv/bin/python manga_sticker.py make example/leaves.json       # the corrected run, in example/leaves-fixed/
.venv/bin/python manga_sticker.py make example/leaves-cover.json # the same picture finished, with a label and doodles
```

A bare photo gets the defaults (dots 8, no `worn` boxes, no words). Anything else goes in a settings file.

## The checks

`make` ends by checking its own exports and writes the result to `check.log`. `check` runs them again.

- The master is 9:16 at 1440 x 2560 and lossless.
- Every pixel outside the sticker, its shadow, the title, the chips and the doodles is the photo's own, bit for bit.
- No word or doodle touches a face.
- The subject is ink on paper: almost no grey more than two pixels from a line's edge.
- The title is read back by Apple's text reader at phone size and at grid size.
- A private box is fully covered.
- The photo file itself was not written to.

A missing photo, a photo that isn't 9:16 or a mask that doesn't belong to the photo stops the run before anything is written.

## How it draws

- **Subject and faces:** Apple's Vision framework, on the Mac (`subject_mask.swift`).
- **Lines:** the line-drawing model from Chan, Durand and Isola, "Learning to generate line drawings that convey geometry
  and semantics" (CVPR 2022), MIT, <https://github.com/carolineec/informative-drawings>, as the ONNX conversion at
  <https://huggingface.co/x-Liola-x/informative-drawings-onnx> (commit `f6030b3`, the `anime` file). A face, a hand or a
  pet's head is drawn a second time on its own, because the model draws eyes and fingers well only when they fill its
  frame.
- **Solid blacks:** extended difference of Gaussians (Winnemoeller, Kyprianidis and Olsen, 2012) along the edge flow
  (Kang, Lee and Chui, 2007), kept only where the photo is truly dark: hair, brows, pupils.
- **Tone:** dots on cloth, pen strokes on hair, short strokes along the lie of fur. Ink or paper, never grey.
- **Words:** the title card, its tag and the labels copy the carousel's own: Gaegu Bold and Gamja Flower, both under the SIL Open Font
  Licence, in `fonts/` with their licences.

## What it can't draw well yet

A dark striped coat. We tried a tabby cat three times: the stripes turn to scratches and the eyes lose their pupils. People come
out best, and a short-haired dog comes out well close up.

## The example photos

`example/dog.jpg` is cropped from
[a CC0 photo on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fawn_and_white_Welsh_Corgi_puppy_standing_on_rear_legs_and_sticking_out_the_tongue.jpg).

`example/leaves.jpg` is from Unsplash (free licence, link above).
