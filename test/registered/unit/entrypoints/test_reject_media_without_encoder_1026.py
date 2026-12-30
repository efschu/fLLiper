"""A text-only boot must refuse image/video/audio input instead of answering about media it never saw."""

from types import SimpleNamespace

import pytest

from flliper.srt.entrypoints.openai.serving_chat import reject_media_without_encoder


def _res(image=None, video=None, audio=None):
    return SimpleNamespace(image_data=image, video_data=video, audio_data=audio)


@pytest.mark.parametrize("kw,kind", [({"image": ["u"]}, "image"), ({"video": ["v"]}, "video"), ({"audio": ["a"]}, "audio")])
def test_text_only_boot_refuses_media(kw, kind):
    with pytest.raises(ValueError, match=kind):
        reject_media_without_encoder(_res(**kw), is_multimodal=False)


def test_text_only_boot_passes_plain_text():
    reject_media_without_encoder(_res(image=[], video=[], audio=[]), is_multimodal=False)
    reject_media_without_encoder(_res(), is_multimodal=False)


def test_multimodal_boot_passes_media():
    reject_media_without_encoder(_res(image=["u"]), is_multimodal=True)
