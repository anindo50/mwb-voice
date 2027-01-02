Binary Voice Studio v3 (local neural voice cloning)

Run START.bat. The browser opens at http://127.0.0.1:18765/. Keep the terminal open.
On another computer, run SETUP.bat once first (Python 3.11, several GB download).

1. Add a voice: record or import 10-20 seconds of clean speech (minimum 6).
2. Pick the voice, type text, press Generate & play.
Reactions such as [laugh], [chuckle] and [sigh] can be typed into the text (English,
Natural mood only).

Moods: natural, calm, sad, happy, excited, angry. Choose one from the list, or type
[happy], [sad] and so on in the text to change mood partway through. Works in English
and Bangla. For the most real emotion, record the same voice again in that mood
(step 1); it is saved as voices\NAME.MOOD.wav and used for that mood.

Model: Chatterbox-Turbo by Resemble AI (MIT license) for English. It runs on this
computer; the model is downloaded once into the models folder. Generated audio
carries Resemble's inaudible "Perth" watermark. Only clone your own voice or one
you have permission to use.

Bangla: type in Bangla letters and the app switches models by itself (the switch
takes a while). It uses BanglaBox (EMTIAZZ/banglabox-bangladeshi-bangla-tts, MIT),
downloaded once. Digits are read as words. For the best Bangla, record the voice
sample in Bangla. Reaction tags are ignored in Bangla.

After an update, close the old window and run START.bat again.

English moods use the original Chatterbox model (MIT); its files come with BanglaBox.

Voices are saved as WAV files in the voices folder. Before cloning, the app removes rumble,
shortens pauses and starts from the best part of the recording; the saved file is not changed.
Tips under the voice list say what would make a recording better. Quality "Best of 3" makes each
sentence up to three times and keeps the one most like the voice. It stops early on a close
match; otherwise it takes three times as long.

The old clip-stitching app (no AI) is at classic.html; its saved library is kept
by the browser as before. See CMUDICT-LICENSE.txt for its dictionary.
