# Ink sticker

Give it a photo. It redraws the person in black ink, puts a paper edge round them, and leaves the rest of the photo alone.

![A photo, the first go, and the finished one](example/before-after.jpg)

It's free. It runs on your Mac, and the tool itself never sends your photo anywhere. The look is
[@warmcorner.ai's](https://www.instagram.com/p/DhDNR-yEROG/). Theirs is made with an image model and a prompt. This one has no prompt: it
draws from the photo itself, so your friend still looks like your friend.

## What you need

- A Mac with macOS 14 or newer. It doesn't work on Windows or on a phone.
- Apple's command line tools. Open Terminal, paste `xcode-select --install`, press return and click Install.
- Python 3.12. The one that comes with Apple's tools is too old. Get it from [python.org](https://www.python.org/downloads/macos/), open the file
  and click through, then open a new Terminal window.
- About 300 MB of room.

## Set it up, once

Open Terminal and paste this:

```sh
git clone https://github.com/richard7ao/ink-sticker.git
cd ink-sticker
sh setup.sh
```

It ends with a line that starts with `ready:`.

## Make one

If you've closed Terminal since, open it and type `cd ink-sticker` first.

1. **Pick the photo.** One big face, lit from the front, mouth closed. A small face gives the pen too little to draw. A person from behind works
   too. A photo straight from an iPhone is fine. Crop it to 9:16 first, in Photos. It should be at least 1080
   pixels wide, so use the original, not one saved from a chat.
2. **Put it in the ink-sticker folder.** Type `open .` and press return, and the folder opens. Drag your photo in, then run this, with your
   photo's name (an iPhone calls it something like `IMG_1234.HEIC`):

   ```sh
   .venv/bin/python manga_sticker.py make my-photo.jpg
   ```

3. **Wait about 15 seconds, then open the new folder, `my-photo-ink`.** `phone.jpg` is the one to post. It's 9:16, the shape of
   a story. For a normal post, crop it to 3:4 first, because Instagram cuts off anything taller. `sticker.png` is the person alone, with nothing
   behind them.

## If the first go isn't right

The cut-out is usually good. But clothes can come out ragged, and teeth get lines round them. You fix that by saying where:
a shape round the jumper, a rubber over the teeth. `example/leaves.json` does exactly that for the picture at the top.

You can write that file yourself: [SETTINGS.md](SETTINGS.md) has every setting and the worked example. Then your photo stays on your Mac.

Or let Claude Code write it. To see what's wrong, it sends your photo and the drawing to Anthropic, the company that makes Claude. It needs a
paid Claude account. If you don't have Claude Code yet, [install it and sign in](https://code.claude.com/docs/en/quickstart) first.

1. In Terminal, in the `ink-sticker` folder, type `claude` and press return.
2. The first time, it asks if you trust this folder. Pick yes with the arrow keys before you press return. If `No, exit` is the one marked, return closes it.
3. Paste this, with your photo's name and your own words where the square brackets are. If it asks before it runs something, read it and say yes.

```
Read SETTINGS.md and example/leaves.json.
I ran manga_sticker.py on my-photo.jpg.
Look at my-photo.jpg and at
my-photo-ink/phone.jpg.

What's wrong: [there are lines round the
teeth]

Write my-photo.json to fix that, run it
and look at the result. Try again until
it's clean. Change nothing else. Save
the new one in my-photo-fixed.
```

The new `phone.jpg` is in the folder `my-photo-fixed`. The first go stays in `my-photo-ink`, so you can compare them.

## What it can't draw

People come out best. Our one dog came out well, close up. We tried a striped cat three times, and the stripes turned to scratches.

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

## The example photos

`example/dog.jpg` is cropped from
[a CC0 photo on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fawn_and_white_Welsh_Corgi_puppy_standing_on_rear_legs_and_sticking_out_the_tongue.jpg).

`example/leaves.jpg` is by Omid Armin, from [Unsplash](https://unsplash.com/photos/girl-wearing-blue-crew-neck-sweater-standing-near-the-tree-during-daytime-6G2G6_rq-B0),
free to use and change.
