import unittest

from subtitle_parser import (
    TimedSegment,
    build_timestamped_transcript,
    build_youtube_deep_link,
    clean_srt_content,
    clean_vtt_content,
    format_timestamp,
    parse_srt_segments,
    parse_timestamp_to_seconds,
    parse_vtt_segments,
)


class TestSubtitleParser(unittest.TestCase):
    def test_timestamp_helpers(self) -> None:
        self.assertAlmostEqual(parse_timestamp_to_seconds("00:01:05,500"), 65.5)
        self.assertAlmostEqual(parse_timestamp_to_seconds("02:10.250"), 130.25)
        self.assertEqual(format_timestamp(65.9), "01:05")
        self.assertEqual(format_timestamp(3665.0), "01:01:05")
        self.assertEqual(build_youtube_deep_link("abc123_-XYZ", 860.7), "https://youtu.be/abc123_-XYZ?t=860")
        self.assertIsNone(build_youtube_deep_link("N/A", 10))

    def test_srt_bom_and_html_entities(self) -> None:
        srt = (
            "\ufeff1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            "<i>Fé</i> &amp; governo&nbsp;ativo\n\n"
            "2\n"
            "00:00:03,000 --> 00:00:06,000\n"
            "Fé &amp; governo&nbsp;ativo\n"
            "na sociedade\n"
        )
        segments = parse_srt_segments(srt)
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].start_seconds, 1.0)
        self.assertAlmostEqual(segments[1].start_seconds, 3.0)
        self.assertEqual(segments[0].text, "Fé & governo ativo")
        self.assertEqual(segments[1].text, "na sociedade")
        self.assertEqual(clean_srt_content(srt), "Fé & governo ativo na sociedade")

    def test_vtt_segments_and_sparse_markers(self) -> None:
        vtt = (
            "WEBVTT\nKind: captions\n\n"
            "00:00:05.000 --> 00:00:10.000\n"
            "Primeiro bloco\n\n"
            "00:00:40.000 --> 00:00:45.000\n"
            "Segundo bloco\n\n"
            "00:01:10.000 --> 00:01:15.000\n"
            "Terceiro bloco\n"
        )
        segments = parse_vtt_segments(vtt)
        self.assertEqual(len(segments), 3)
        self.assertEqual(clean_vtt_content(vtt), "Primeiro bloco Segundo bloco Terceiro bloco")

        marked = build_timestamped_transcript(segments, marker_interval_sec=60.0)
        self.assertIn("[00:05] Primeiro bloco Segundo bloco", marked)
        self.assertIn("[01:10] Terceiro bloco", marked)


if __name__ == "__main__":
    unittest.main()
