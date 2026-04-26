from context8 import main


def test_main_prints_greeting(capsys) -> None:
    main()

    assert capsys.readouterr().out == "Hello from context8!\n"
