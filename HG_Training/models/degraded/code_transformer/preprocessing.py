"""Delegate to the exact clean implementation bundled with the checkpoint/export."""


def prepare_image(image, io):
    from .clean import prepare_image as prepare
    return prepare(image, io)


def valid_mask(geometry, io):
    from .clean import valid_mask as make_mask
    return make_mask(geometry, io)
