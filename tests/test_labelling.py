from label_faces import outer_boxes, without_outer_boxes, yolo_lines


def test_box_around_the_whole_person_is_flagged():
    person, face = [400, 200, 1600, 1080], [700, 450, 1230, 970]
    assert outer_boxes([person, face]) == {0}
    assert without_outer_boxes([person, face]) == [face]


def test_two_separate_faces_are_fine():
    assert outer_boxes([[100, 100, 300, 300], [500, 120, 690, 320]]) == set()


def test_the_same_box_twice_keeps_one():
    box = [100, 100, 300, 300]
    assert without_outer_boxes([box, list(box)]) == [box]


def test_yolo_label_format():
    assert yolo_lines([[0, 0, 960, 540]], 1920, 1080) == ["0 0.250000 0.250000 0.500000 0.500000"]
