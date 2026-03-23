import io, sys, unittest
stream = io.StringIO()
runner = unittest.TextTestRunner(stream=stream, verbosity=2)
tests = unittest.defaultTestLoader.discover('tests/')
runner.run(tests)
with open('clean_test_out.txt', 'w', encoding='utf-8') as f:
    f.write(stream.getvalue())
