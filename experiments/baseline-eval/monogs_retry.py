"""Retry failed experiment attempts without rerunning successful ones."""


def run_attempts(run_one, *, max_attempts=3):
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    for number in range(1, max_attempts + 1):
        result = run_one(number)
        if result['success']:
            return result, number
    return result, max_attempts
