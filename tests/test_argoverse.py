from tools.get_argoverse import nearest


def test_each_scan_gets_the_closest_picture():
    assert nearest([0, 12, 18, 99], [0, 10, 20, 30]).tolist() == [0, 1, 2, 3]
