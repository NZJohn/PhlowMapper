"""Run:  .venv\\Scripts\\python.exe -m unittest discover tests"""
import json
import sys
import tempfile
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from synth import SR, song  # noqa: E402

from phlowmapper.analysis import GRID_LEAD, analyse  # noqa: E402
from phlowmapper.batch import Job, Settings, make_all  # noqa: E402
from phlowmapper.check import check_map  # noqa: E402
from phlowmapper.convert import convert  # noqa: E402
from phlowmapper.game import install, level_hash, write_playlist  # noqa: E402
from phlowmapper.mapper import DIFFICULTIES, MIRROR, make_notes, plan_rhythm  # noqa: E402
from phlowmapper.structure import find_structure  # noqa: E402


def quiet(_):
    pass


class Timing(unittest.TestCase):
    def check(self, limit_ms=12, **kw):
        y, beats = song(**kw)
        a = analyse(y, SR)
        # The grid is deliberately 9 ms early, like the official maps.
        err = [np.abs(a.slot_times + GRID_LEAD - b).min() * 1000 for b in beats]
        self.assertLess(np.percentile(err, 95), limit_ms, kw)
        return a

    def test_steady(self):
        for i, bpm in enumerate((90, 128, 140.37, 174)):
            a = self.check(bpm=bpm, seed=i, limit_ms=4)
            self.assertAlmostEqual(a.bpm, bpm, delta=0.02)
            self.assertTrue(a.constant_tempo)

    def test_changing_tempo(self):
        self.assertFalse(self.check(bpm=120, drift=.06, seed=6).constant_tempo)

    def test_swing(self):
        self.assertEqual(self.check(bpm=110, swing=True, seed=5).subdiv, 3)


class Shape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # verse, chorus, another verse, the same chorus: 8 bars of 2 seconds each
        half = 16 * SR
        one = song(bpm=120, seconds=32, offset=0, seed=1)[0]
        two = song(bpm=120, seconds=32, offset=0, seed=2)[0]
        cls.a = analyse(np.concatenate([one[:half] * .6, one[half:], two[:half] * .6, one[half:]]), SR)
        cls.shape = find_structure(cls.a)

    def test_finds_the_chorus_and_the_repeat(self):
        s, bar = self.shape, 16
        t = np.interp(s.first + (np.arange(len(s.source)) + .5) * bar,
                      np.arange(len(self.a.slot_times)), self.a.slot_times)
        loud = ((t > 16) & (t < 32)) | ((t > 48) & (t < 64))
        self.assertGreaterEqual(np.mean(s.chorus == loud), .9)
        again = np.flatnonzero((t > 48) & (t < 64))
        before = [int(np.argmin(np.abs(t - (t[b] - 32)))) for b in again]
        self.assertGreaterEqual(np.mean(s.source[again] == s.source[before]), .8)

    def test_repeats_get_the_same_or_mirrored_moves(self):
        for name in ("Hard", "Expert", "ExpertPlus"):
            notes = make_notes(self.a, DIFFICULTIES[name], 1, plan_rhythm(self.a)[name])
            near = lambda t: round(t * 8)                              # 1/4 beat = 1/8 s
            first = {(near(n.t), n.hand, n.x, n.y, n.d) for n in notes if 16 <= n.t < 31.9}
            later = {(near(n.t - 32), n.hand, n.x, n.y, n.d) for n in notes if 48 <= n.t < 63.9}
            flip = {(t, 1 - h, 3 - x, y, int(MIRROR[d])) for t, h, x, y, d in first}
            self.assertGreater(len(later & (first | flip)) / len(later), .5, name)

    def test_one_hand_combos_and_no_endless_alternating(self):
        same: list = []
        for bpm in (128, 175):
            a = analyse(song(bpm=bpm, seconds=90, seed=6)[0], SR)
            notes = make_notes(a, DIFFICULTIES["Expert"], 1, plan_rhythm(a)["Expert"])
            hands: dict = {}
            for n in notes:
                hands.setdefault(n.t, set()).add(n.hand)
            order = [(t, 2 if len(h) > 1 else min(h)) for t, h in hands.items()]
            # Only where one hand has the time to go twice.
            same += [p == q for (s, p), (t, q) in zip(order, order[1:])
                    if 2 not in (p, q) and t - s >= DIFFICULTIES["Expert"].hand_gap]
            longest = run = 1
            for (s, _), (t, _) in zip(order, order[1:]):
                run = run + 1 if t - s < .15 else 1
                longest = max(longest, run)
            self.assertLessEqual(longest, 16)
        self.assertTrue(.2 < np.mean(same) < .5, np.mean(same))


class Maps(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def mp3(self, name="Some Artist - My Song.mp3", **kw):
        y, beats = song(**kw)
        with sf.SoundFile(self.dir / name, "w", SR, 2, format="MP3") as f:
            for i in range(0, len(y), 65536):
                f.write(y[i:i + 65536])
        return self.dir / name, beats

    def test_playable_slow(self):
        self.playable_and_harder_each_step(dict(bpm=85), dict(bpm=100, seed=1))

    def test_playable_medium(self):
        self.playable_and_harder_each_step(dict(bpm=128, seed=2), dict(bpm=150, seed=3))

    def test_playable_fast(self):
        self.playable_and_harder_each_step(dict(bpm=174, seed=4), dict(bpm=190, seed=5))

    def test_playable_uneven(self):
        self.playable_and_harder_each_step(dict(bpm=110, swing=True), dict(bpm=120, drift=.08))

    def playable_and_harder_each_step(self, *cases):
        for kw in cases:
            kw["seconds"] = 45
            path, _ = self.mp3(**kw)
            for seed in (1, 2, 3):
                r = convert(path, self.dir / "out", seed=seed, log=quiet)
                self.assertEqual(r.report.problems, [], kw)
                nps = [r.report.stats[n]["nps"] for n in DIFFICULTIES]
                self.assertTrue(all(b > a * 1.03 for a, b in zip(nps, nps[1:])), (kw, nps))
                for s in r.report.stats.values():
                    self.assertTrue(.36 < s["left"] < .64, (kw, s))

    def test_files_and_sync(self):
        path, beats = self.mp3(bpm=128, seconds=40)
        r = convert(path, self.dir / "out", log=quiet)
        self.assertEqual(r.folder.name, "Some Artist - My Song")
        info = json.loads((r.folder / "Info.dat").read_text("utf-8"))
        self.assertEqual((info["_songName"], info["_songAuthorName"]), ("My Song", "Some Artist"))
        names = {f.name for f in r.folder.iterdir()}
        self.assertEqual(set(zipfile.ZipFile(r.zip_path).namelist()), names)
        self.assertEqual(len(names), 3 + 5)
        # Notes line up with the drum hits in the audio the game will play.
        src, _ = sf.read(path, dtype="float32")
        out, _ = sf.read(r.folder / "song.egg", dtype="float32")
        pad = (len(out) - len(src)) / SR
        self.assertLess(np.abs(out[-len(src):] - src).mean(), .02)
        easy = json.loads((r.folder / "EasyStandard.dat").read_text("utf-8"))["colorNotes"]
        half = np.concatenate([beats, beats[:-1] + np.diff(beats) / 2])
        off = [np.abs(n["b"] * 60 / 128 - pad - half).min() for n in easy]
        self.assertLess(np.percentile(off, 95), .014)
        self.assertLess(max(n["b"] * 4 % 1 for n in easy), .001)

    def test_opus_makes_the_same_map_as_mp3(self):
        import base64
        import mutagen
        from mutagen.flac import Picture
        from phlowmapper.audio import default_cover
        y, _ = song(bpm=128, seconds=40)
        two = np.column_stack([y, y]) if y.ndim == 1 else y
        at48 = resample_poly(two, 160, 147, axis=0).astype(np.float32)      # opus is always 48 kHz
        with sf.SoundFile(self.dir / "a.opus", "w", 48000, 2, format="OGG", subtype="OPUS") as f:
            for i in range(0, len(at48), 48000):
                f.write(at48[i:i + 48000])
        pic = Picture()
        pic.data, pic.mime, pic.type = default_cover(1), "image/png", 3
        tags = mutagen.File(self.dir / "a.opus")
        tags["title"], tags["artist"] = "My Song", "Some Artist"
        tags["metadata_block_picture"] = base64.b64encode(pic.write()).decode()
        tags.save()
        made = []
        for path in (self.mp3(bpm=128, seconds=40)[0], self.dir / "a.opus"):
            r = convert(path, self.dir / "out", log=quiet)
            self.assertEqual(r.report.problems, [])
            self.assertEqual(r.folder.name, "Some Artist - My Song")
            made.append([(r.folder / f.name).read_bytes() for f in sorted(r.folder.glob("*Standard.dat"))])
            self.assertEqual(len(made[-1]), 5)
            if path.suffix == ".opus":
                self.assertEqual((r.folder / "cover.png").read_bytes(), pic.data)
        self.assertEqual(made[0], made[1])       # every note, wall and light

    def test_other_files_start_at_the_same_moment(self):
        import av
        from phlowmapper.audio import MUSIC, load_audio
        y, _ = song(bpm=128, seconds=20)
        y = np.column_stack([y, y]) if y.ndim == 1 else y
        at48 = resample_poly(y, 160, 147, axis=0).astype(np.float32)
        for name, codec in (("a.m4a", "aac"), ("b.m4a", "libopus"), ("a.webm", "libopus"), ("a.mka", "aac"),
                            ("a.wma", "wmav2"), ("a.aiff", "pcm_s16be"), ("a.mp4", "aac"), ("a.aac", "aac")):
            self.assertIn(Path(name).suffix, MUSIC)
            with av.open(str(self.dir / name), "w", format="ipod" if name == "a.m4a" else
                         "mp4" if name == "b.m4a" else None) as f:
                stream = f.add_stream(codec, rate=48000, layout="stereo")
                if codec != "pcm_s16be":
                    stream.bit_rate = 192000
                fmt = stream.codec_context.format.name
                to = av.AudioResampler(format=fmt, layout="stereo", rate=48000,
                                       frame_size=stream.codec_context.frame_size or 1024)
                whole = av.AudioFrame.from_ndarray(at48.T.copy(order="C"), format="fltp", layout="stereo")
                whole.sample_rate = 48000
                at = 0
                for frame in to.resample(whole) + to.resample(None):
                    frame.pts, frame.time_base, at = at, Fraction(1, 48000), at + frame.samples
                    f.mux(stream.encode(frame))
                f.mux(stream.encode(None))
            back, sr = load_audio(self.dir / name)
            self.assertEqual((sr, back.shape[1]), (48000, 2), name)
            part = at48[48000 * 5:48000 * 9, 0]
            near = back[48000 * 5 - 6000:48000 * 9 + 6000, 0]
            shift = (int(correlate(near, part, "valid", "fft").argmax()) - 6000) / 48
            # .aac and .wma cannot say how much silence the encoder added.
            self.assertLess(abs(shift), 50 if name in ("a.aac", "a.wma") else .1, (name, shift))

    def test_remembers_only_the_same_recording(self):
        from phlowmapper.analysis import _features, prepare
        from phlowmapper.memory import recall
        y = song(bpm=128, seconds=20)[0]
        one = _features(prepare(y.reshape(len(y), -1), SR))
        self.assertIs(recall(one, 20.0, self.dir, "A", "B")[0], one)
        late = np.roll(y.reshape(len(y), -1), SR // 40, axis=0)
        other = song(bpm=131, seconds=20, seed=9)[0]
        for sound in (late, other.reshape(len(other), -1)):
            new = _features(prepare(sound, SR))
            self.assertIs(recall(new, 20.0, self.dir, "A", "B")[0], new)
        next((self.dir / ".heard").glob("*.npz")).write_bytes(b"damaged")
        self.assertIs(recall(one, 20.0, self.dir, "A", "B")[0], one)

    def test_same_song_same_map_and_rerun(self):
        path, _ = self.mp3(bpm=128, seconds=30)
        r = convert(path, self.dir / "out", log=quiet)
        first = (r.folder / "ExpertStandard.dat").read_bytes()
        r = convert(path, self.dir / "out", ["Expert"], log=quiet)
        self.assertEqual(first, (r.folder / "ExpertStandard.dat").read_bytes())
        self.assertFalse((r.folder / "EasyStandard.dat").exists())
        self.assertFalse(list((self.dir / "out").glob(".making*")))

    def test_checker_catches_bad_maps(self):
        path, _ = self.mp3(bpm=128, seconds=30)
        r = convert(path, self.dir / "out", ["Hard"], log=quiet)
        f = r.folder / "HardStandard.dat"
        data = json.loads(f.read_text("utf-8"))
        for n in data["colorNotes"]:
            n["d"], n["x"], n["y"] = 1, 1, 1
        f.write_text(json.dumps(data), "utf-8")
        text = " ".join(check_map(r.folder).problems)
        for expected in ("double swing", "blocks the view", "one swing cannot hit"):
            self.assertIn(expected, text)

    def test_walls_bombs_and_chains(self):
        path, _ = self.mp3(bpm=128, seconds=60)
        r = convert(path, self.dir / "out", log=quiet)
        self.assertEqual(r.report.problems, [])
        total = {p: sum(s[p] for s in r.report.stats.values()) for p in ("walls", "bombs", "chains")}
        self.assertTrue(all(total.values()), total)
        blocks = {f.name: json.loads(f.read_text("utf-8"))["colorNotes"] for f in r.folder.glob("*Standard.dat")}
        plain = convert(path, self.dir / "out", log=quiet, walls=False, bombs=False, chains=False)
        for f in plain.folder.glob("*Standard.dat"):
            data = json.loads(f.read_text("utf-8"))
            self.assertEqual(data["obstacles"] + data["bombNotes"] + data["burstSliders"], [])
            self.assertEqual(data["colorNotes"], blocks[f.name])      # the blocks do not depend on them

    def test_checker_catches_unfair_extras(self):
        path, _ = self.mp3(bpm=128, seconds=30)
        r = convert(path, self.dir / "out", ["Hard"], log=quiet, walls=False, bombs=False, chains=False)
        f = r.folder / "HardStandard.dat"
        good = f.read_text("utf-8")
        n = json.loads(good)["colorNotes"][5]
        wall = {"b": n["b"], "d": 1, "x": n["x"], "y": 0, "w": 1, "h": 5}
        chain = {k: n[k] for k in "bxycd"} | {"tb": n["b"] + .1, "tx": n["x"], "ty": n["y"], "sc": 4, "s": 1}
        for part, things, expected in (
                ("bombNotes", [{"b": n["b"] + .1, "x": n["x"], "y": n["y"]}], "bomb on top of a block"),
                ("bombNotes", [{"b": 1, "x": 1, "y": 1}], "bomb blocks the view"),
                ("obstacles", [wall], "note inside or hidden behind a wall"),
                ("obstacles", [wall | {"b": .5, "x": 1, "w": 2}], "no way out"),
                ("obstacles", [wall | {"b": .5, "x": 1, "d": .1}, wall | {"b": .7, "x": 2, "d": .1}], "no time to move"),
                ("burstSliders", [chain], "invalid chain"),
                ("burstSliders", [chain | {"b": n["b"] + .3}], "chain without a block")):
            f.write_text(json.dumps(json.loads(good) | {part: things}), "utf-8")
            self.assertIn(expected, " ".join(check_map(r.folder).problems))

    def fake_game(self):
        game = self.dir / "game"
        (game / "Beat Saber_Data/CustomLevels").mkdir(parents=True)
        (game / "Beat Saber.exe").touch()
        return game

    def test_many_songs_into_the_game(self):
        # Two songs with the same title, one broken file, and one more song.
        (self.dir / "b").mkdir()
        a, _ = self.mp3("X - Same.mp3", bpm=120, seconds=20)
        b, _ = self.mp3("b/X - Same.mp3", bpm=140, seconds=20, seed=1)
        c, _ = self.mp3("Y - Other.mp3", bpm=100, seconds=20, seed=2)
        bad = self.dir / "bad.mp3"
        bad.write_bytes(b"nope" * 500)
        game, events = self.fake_game(), []
        r = make_all([Job(p) for p in (a, b, bad, c)],
                     Settings(self.dir / "out", ["Hard"], game=game, playlist="Mix: 1", workers=2),
                     lambda *e: events.append(e))
        self.assertEqual(sorted(i for i, _ in r.done), [0, 1, 3])
        self.assertEqual([i for i, _ in r.failed], [2])
        levels = game / "Beat Saber_Data/CustomLevels"
        self.assertEqual({f.name for f in levels.iterdir()},
                         {f"{n} (PhlowMapper)" for n in ("X - Same", "X - Same (2)", "Y - Other")})
        songs = json.loads(r.playlist.read_text("utf-8"))["songs"]
        self.assertEqual([s["songName"] for s in songs], ["X - Same", "X - Same", "Y - Other"])
        self.assertEqual({s["hash"] for s in songs}, {level_hash(f) for f in levels.iterdir()})
        self.assertEqual(r.playlist.parent, game / "Playlists")

    def test_never_replaces_other_peoples_files(self):
        path, _ = self.mp3("Z - Song.mp3", bpm=120, seconds=20)
        r = convert(path, self.dir / "out", ["Hard"], log=quiet)
        game = self.fake_game()
        other = game / "Beat Saber_Data/CustomLevels/Z - Song (PhlowMapper)"
        other.mkdir()
        (other / "Info.dat").write_text('{"_levelAuthorName": "Someone"}', "utf-8")
        with self.assertRaises(ValueError):
            install(r.folder, game)
        self.assertTrue((other / "Info.dat").exists())
        (game / "Playlists").mkdir()
        (game / "Playlists/Mine.bplist").write_text('{"playlistAuthor": "Me"}', "utf-8")
        with self.assertRaises(ValueError):
            write_playlist("Mine", [("Z", r.folder)], game / "Playlists")

    def test_replaces_maps_made_under_the_old_name(self):
        path, _ = self.mp3("Z - Song.mp3", bpm=120, seconds=20)
        r = convert(path, self.dir / "out", ["Hard"], log=quiet)
        levels = self.fake_game() / "Beat Saber_Data/CustomLevels"
        old, other = levels / "Z - Song (Auto Mapper)", levels / "Y - Song (Auto Mapper)"
        for folder in (old, other):
            folder.mkdir()
            (folder / "Info.dat").write_text('{"_levelAuthorName": "Auto Mapper"}', "utf-8")
        install(r.folder, levels.parent.parent)
        self.assertEqual({f.name for f in levels.iterdir()}, {"Z - Song (PhlowMapper)", other.name})
        # A map somebody else made stays, whatever its folder is called.
        old.mkdir()
        (old / "Info.dat").write_text('{"_levelAuthorName": "Someone"}', "utf-8")
        install(r.folder, levels.parent.parent)
        self.assertTrue(old.exists())
        lists = self.dir / "lists"
        lists.mkdir()
        (lists / "Mix.bplist").write_text('{"playlistAuthor": "Auto Mapper"}', "utf-8")
        write_playlist("Mix", [("Z", r.folder)], lists)

    def test_density(self):
        y, _ = song(bpm=128, seconds=40)
        a = analyse(y, SR)
        few, normal, many = (len(plan_rhythm(a, k)["Hard"]) for k in (.6, 1, 1.4))
        self.assertLess(few, normal)
        self.assertLess(normal, many)

    def test_bad_input(self):
        bad = self.dir / "bad.mp3"
        bad.write_bytes(b"this is not music" * 100)
        with self.assertRaises(ValueError):
            convert(bad, self.dir / "out", log=quiet)
        sf.write(self.dir / "silent.wav", np.zeros((SR * 12, 2)), SR)
        with self.assertRaises(ValueError):
            convert(self.dir / "silent.wav", self.dir / "out", log=quiet)


if __name__ == "__main__":
    unittest.main()
