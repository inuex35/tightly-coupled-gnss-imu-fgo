from cssrlib.gnss import rSigRnx, uGNSS

from gnss_fgo.utils import auto_detect_signals_with_doppler


def test_common_bands_in_priority_order_with_rover_doppler():
    def signals(names):
        return {uGNSS.GPS: dict(enumerate(map(rSigRnx, names.split())))}

    rover = signals('GC5Q GL5Q GS5Q GD5Q GC2W GL2W GS2W GD2W '
                    'GC1C GL1C GS1C GD1C GC1W GD1W')
    base = signals('GC1C GL1C GS1C GD1C GC2W GL2W GC5Q GL5Q GS5Q')
    # L2 lacks base SNR. Keep the first L1 code and the last L1 Doppler.
    selected, reference = auto_detect_signals_with_doppler(rover, base)
    common = 'GC1C GL1C GS1C GC5Q GL5Q GS5Q'.split()
    assert list(map(str, selected)) == common + ['GD1W', 'GD5Q']
    assert list(map(str, reference)) == common
