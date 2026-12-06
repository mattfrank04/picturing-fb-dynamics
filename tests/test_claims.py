"""Regression test for the attribution of the Fourier certificate."""
import claims
import certify_xi_integer as ci


def test_bounds_report(monkeypatch, capsys):
    # Run the actual Fourier certificate; stub the independent checks
    # (which have their own tests) to avoid repeating the slow sweep.
    monkeypatch.setattr(ci, 'certify_negative', lambda: (7364, 5000, 3000))
    monkeypatch.setattr(ci, 'certify_lower', lambda: None)
    monkeypatch.setattr(ci, 'certify_upper', lambda: 473717)
    claims.bounds_on_xi()
    output = capsys.readouterr().out
    primary = output.split('[Prop. 6.6, Cor. 6.7, App. B]', 1)[1].split(
        '[Not in paper (independent check)]', 1)[0]
    assert '1.09e-4 < -xi_- < 1.6e-4' in primary
    assert '1.09e-4 < xi_+ < 1.61e-4' in primary
    assert 'exactly one nondegenerate maximum and minimum' in primary
    assert 'minimal period 1' in primary
    assert 'longer than 1/3' not in primary
    assert 'of length > 1/3' in output.split(
        '[Not in paper (independent check)]', 1)[1]
