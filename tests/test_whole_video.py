"""Check the stages over the whole video on synthetic tracks."""

import numpy as np

from holdtrack.whole_video import contact, masks, video
from holdtrack.whole_video.pieces import cut
from holdtrack.whole_video.run import write_tracks


def scene(*columns):
    """Two persons over 80 frames, side by side. columns: the object of each pass on each row."""
    frames = np.repeat(np.arange(1, 81), 2)
    person = np.tile([1, 2], 80)
    left = np.where(person == 1, 100.0, 400.0)
    boxes = np.c_[left, np.full(160, 50.0), left + 60, np.full(160, 250.0)]
    names = video.PASSES[: len(columns)]
    return video.Video(frames, person, boxes, names, np.stack(columns, 1))


def test_boxes_are_paired_one_to_one():
    first = np.array([[0.0, 0, 10, 10], [20, 0, 30, 10]])
    second = np.array([[21.0, 0, 31, 10], [0, 1, 10, 11], [100, 0, 110, 10]])
    rows, columns = video.pair(first, second)
    assert rows.tolist() == [0, 1] and columns.tolist() == [1, 0]


def test_a_track_is_attached_to_the_box_it_lies_on():
    v = scene(np.zeros(160, int))
    tracks = v.frames, 10 * v.identities, v.boxes + 1.0
    assert (video.attach(v.frames, v.boxes, tracks) == 10 * v.identities).all()


def test_a_piece_ends_where_a_pass_changes_person():
    person = np.tile([1, 2], 80)
    exchanged = np.where(np.repeat(np.arange(1, 81), 2) > 40, 3 - person, person)
    whole, parts = (cut(scene(person, person, last)) for last in (person, exchanged))
    assert len(whole.length) == 2 and len(parts.length) == 4
    assert sorted(parts.start.tolist()) == [1, 1, 41, 41]


def test_one_mask_is_given_to_one_row():
    v = scene(np.zeros(160, int))
    around = np.c_[v.frames, v.identities + 5, v.boxes]
    assert (masks.objects_of_rows(v.frames, v.boxes, around) == v.identities + 5).all()


def test_tracks_are_written_in_order(tmp_path):
    path = tmp_path / "tracks.txt"
    write_tracks(path, np.array([2, 1]), np.array([9, 4]), np.array([[1.0, 2, 4, 6], [0, 0, 3, 5]]))
    assert path.read_text().splitlines() == [
        "1,1,0.000,0.000,3.000,5.000,1,-1,-1,-1",
        "2,2,1.000,2.000,3.000,4.000,1,-1,-1,-1",
    ]


def test_the_features_of_a_contact_have_names():
    assert len(set(contact.FEATURES)) == len(contact.FEATURES)
