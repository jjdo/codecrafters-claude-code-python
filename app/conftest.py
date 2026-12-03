def pytest_configure(config):
    config.addinivalue_line("markers", "skill(**kwargs): Define a skill")
