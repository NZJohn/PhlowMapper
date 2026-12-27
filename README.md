# PhlowMapper

Turns songs (mp3, opus, m4a, wav, ogg, flac and more) into Beat Saber maps with five levels, many songs
at a time. Which sounds get a block, and how the swings follow each other, was learned
from the maps that come with the game and its DLC.

**Made for Beat Saber 1.40.8 on PC.** That is the version it was built, tested and played with, and the
version whose official maps it learned from. Other versions may work, but have not been tested.

A fan project for Windows, not made or endorsed by Beat Games. It contains no songs and no official maps.

## Using it

1. Download this project (green **Code** button, *Download ZIP*) and unpack it anywhere.
   You need [Python 3.10 or newer](https://www.python.org/downloads/).
2. Double-click **PhlowMapper.bat** (or drop songs or folders onto it).
3. Add songs, choose your options, press **Make maps**.
4. With *Put into Beat Saber* ticked, the maps go straight into the game's
   `CustomLevels`; *Link songs in a playlist* joins them into one in-game playlist.
   Restart the game if it was running.

The program also works out the shape of the song: parts that come back get the same
rhythm and the same (or mirrored) moves, the chorus is a little bigger, and one hand
regularly takes the lead for a short combo. The log shows where it heard the chorus.

A copy of every map, plus a .zip for sharing or for a Quest, is kept in `maps`.
The program only ever replaces maps and playlists it made itself.
Every type of file gives the same map: `maps\.heard` remembers how a song sounded the first
time, and an mp3, opus or m4a of the same recording uses that again. Safe to delete.
The first run on a new computer downloads five libraries.

Walls, bombs and chains are placed the way official maps of that level do it; untick any of
them under *Also place*. A wall never hides the next block, and no swing
starts or ends in a wall. Low sounds lean towards swings down, high sounds towards swings up.
Two blocks at once, stacks and moves from one swing to the next are
only used if at least two official songs use them at that same level. The maps use the
newer map format (3.3.0), which chains need.

## If a map feels off

* Notes drift from the music, or feel shifted: select the song, press **Set BPM...** and
  type its real BPM.
* Too busy or too empty: move the *Amount of notes* slider.
* Want another version of the same map: use `--seed` with any number (below).

*Songs at the same time* goes up to twice the number of threads your processor has. More is not
always faster: on a PC with 12 threads, 12 at once was fastest and 24 was slower. Each song needs
up to about 0.5 GB of memory.

## Command line

    .venv\Scripts\python.exe run.py "D:\Music\Party" --install --playlist "Party mix"
    .venv\Scripts\python.exe run.py song.mp3 --no-bombs --no-chains
    .venv\Scripts\python.exe run.py song.mp3 -d Hard -d Expert --bpm 128 --seed 7

## How it learned, and learning again

`phlowmapper/style.npz` holds statistics, not maps: how often each swing follows another,
how the hands pair up, when and where walls, bombs and chains come, which rhythms at least three songs share, and small neural
networks that judge which sounds deserve a block and how busy each bar should be.

It learned from all 302 official songs in Beat Saber 1.40.8, DLC included; 30 electronic ones count three
times. To score it fairly, `--check` makes three extra versions that each never hear one
third of the songs, and judges every song with the version that never heard it. So a
good score cannot come from knowing the song. To rebuild it (about 10 minutes; it only reads the files of your own copy of the game):

    .venv\Scripts\python.exe -m pip install -r learn\requirements.txt
    .venv\Scripts\python.exe learn\extract.py "C:\path\to\Beat Saber" learn\work
    .venv\Scripts\python.exe learn\train.py learn\work
    .venv\Scripts\python.exe learn\train.py learn\work --check learn\work\check

The chorus finder learned from `learn/chorus_times.json`: times at which sung lines come
back (from lrclib.net; no words are stored). It is judged on songs where people marked
the chorus (Harmonix Set, MIT licence), which it never learns from.

On top of that, `phlowmapper/check.py` re-reads every finished map and reports anything
unfair to a player.

Tests: `.venv\Scripts\python.exe -m unittest discover tests`
