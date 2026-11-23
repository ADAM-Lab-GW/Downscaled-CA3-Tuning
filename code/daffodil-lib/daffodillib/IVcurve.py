"""

October 2020
Brian Hoskins
IV curve application that uses Daffodil board

# from Board import controller

These functions import the board and supportive functions.

The key thing improted, is the controller and it's dependencies. 
What this allows is for you to implement programs.

Using the dependent models of the parts, all communication should occur exactly 
as it would be either the real Daffodil Board or with the model API.

If the imported library for the real board doesn't include certain libraries, 
such as the functions mapping ADC/DAC values to physical quantities. 
Those would need to be externally created.
"""
import numpy as np
import time as t
import parameters as prm
import hardware_read_write as hrw

sleep_time = 1 / 1000
DEBUG = True


def IVsweep_parallel(
    board,
    kernel,
    x,
    vstart,
    vend,
    step_mult,
    vgate,
    vref,
    backwards=False,
    configure=True,
):
    """
    The IVsweep function is designed to select an arbitrary device and do an IV sweep.
    It lets you select a kernel a column (x) or row (y) value.
    It lets you set a starting and end voltage.
    It lets you select what multiple of the DAC precision you would like to step
      through these biases.
    It lets you select a gate bias to apply to the device.
    It does not sweep gate bias.
    It does not, as this time, let you specify a number of clock cycles
    with which to program the device.

    It only supports single quadrant applications. the voltage should either be
        positive to positive or negative to negative.
    single quadrant sweep is enforced because crossing quadrants is degenerate.
    You would need to specify a reference bias on the transimpance amplifiers.
    """

    if vend * vstart < 0:  # this guarantueess single quadrant sweeps
        raise ValueError("No Negative numbers requires only single quadrant sweeps!")

    # this code converts the voltages into dac code.
    dac_code_start = board.dac_invertvout(abs(vstart))
    dac_code_end = board.dac_invertvout(abs(vend))
    gate_code = board.dac_invertvout(abs(vgate))
    ref_code = board.dac_invertvout(abs(vref))
    ground_code = board.dac_invertvout(abs(board.vground))

    # if you haven't selected the device, it will assert that device.
    # it selects the kern and then disables all the other col/rows.
    if configure:
        for i in range(board.xdim):
            board.COL_EN_tobe[i] = 0
        for i in range(board.ydim):
            board.ROW_EN_tobe[i] = 0
        board.set_kernel(kernel)  # one of the 32 kernels is selected
    # the column we want is selected
    if backwards:
        board.ROW_EN_tobe[x] = 1
    else:
        board.COL_EN_tobe[x] = 1
    gatebiases = []
    rowbiases = []
    colbiases = []

    # we start by giving everything zero
    for i in range(board.xdim):
        if backwards:
            gatebiases.append(gate_code)
        else:
            gatebiases.append(ground_code)
        colbiases.append(ground_code)
    for i in range(board.ydim):
        rowbiases.append(ground_code)

    # for our selected device, we bias it's gate
    gatebiases[x] = gate_code

    # we now tell the DACs to ground everything and bias our gate.
    board.setrefopamp(ref_code)
    board.setgatedacs(gatebiases)
    board.setcoldacs(colbiases)
    board.setrowdacs(rowbiases)

    if backwards:
        for i in range(board.ydim):
            board.COL_EN_tobe[i] = 1
    else:
        for i in range(board.xdim):
            board.ROW_EN_tobe[i] = 1
    # t.sleep(sleep_time)

    # these store the IV curve
    currentlist = []
    voltagelist = []

    # dac_code_start = ground_code
    steps = (
        dac_code_end - dac_code_start
    ) // step_mult  # this is  how many steps we will take

    # if vend < 0 or vstart < 0 :
    if backwards:
        # TODO
        # if we are in the negative valued region, we do a backward pass.
        # we will apply to rows and measure currents on columns
        # for i in range(board.xdim): board.COL_EN_tobe[i]=0

        board.config_backward_pass()
        rowbiases[x] = dac_code_start
        for i in range(steps):
            board.setrowdacs(rowbiases)
            # we set our bias and assert an event
            board.event()
            # we attach our voltage to the voltage list by converting
            #  the register value to a voltage
            voltagelist.append(
                -board.dac_calcvout(rowbiases[x]) + board.dac_calcvout(ref_code)
            )
            # we readout the ADC value, convert it to a voltage, and finally a
            #  current using the potentiometer value
            for i in range(board.xdim):
                board.COL_EN_tobe[i] = 1
            t.sleep(sleep_time)
            currentlist.append(
                -(
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )
            rowbiases[x] += 1 * step_mult
            t.sleep(sleep_time)
        rowbiases[x] = dac_code_end

        for i in range(steps):
            # we repeat what we did above, except now we are counting down!
            board.setrowdacs(rowbiases)
            board.event()
            voltagelist.append(
                -board.dac_calcvout(rowbiases[x]) + board.dac_calcvout(ref_code)
            )
            for i in range(board.xdim):
                board.COL_EN_tobe[i] = 1
            t.sleep(sleep_time)
            currentlist.append(
                -(
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )
            rowbiases[x] += -1 * step_mult
            t.sleep(sleep_time)

        if rowbiases[x] != dac_code_start:
            # if we don't end exactly at the start, we do a start voltage measurement.
            # It will close a nice loop
            rowbiases[x] = dac_code_start
            board.setrowdacs(rowbiases)
            board.event()
            voltagelist.append(
                -board.dac_calcvout(rowbiases[x]) + board.dac_calcvout(ref_code)
            )
            for i in range(board.xdim):
                board.COL_EN_tobe[i] = 1
            t.sleep(sleep_time)
            currentlist.append(
                -(
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )

    else:
        board.config_forward_pass()
        # since we are in the positive quadrant, we can specify a forward pass
        # we will apply to columns and measure currents on rows
        colbiases[x] = dac_code_start
        for i in range(steps):
            board.setcoldacs(colbiases)  # , ref_code, gatebiases, rowbiases)
            # we set or bias and assert an event
            board.event()
            # we attach our voltage to the voltage list by converting the
            #  register value to a voltage
            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            # we readout the ADC value, convert it to a voltage,
            #  and finally a current using the potentiometer value
            for i in range(board.ydim):
                board.ROW_EN_tobe[i] = 1
            t.sleep(0.001)
            currentlist.append(
                (
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )
            colbiases[x] += 1 * step_mult
        colbiases[x] = dac_code_end

        # for i in range(board.ydim): board.ROW_EN_tobe[i]=0
        for i in range(steps):
            # now we go in the opposite direction!
            board.setcoldacs(colbiases)
            board.event()
            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            for i in range(board.ydim):
                board.ROW_EN_tobe[i] = 1
            t.sleep(sleep_time)
            currentlist.append(
                (
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )
            colbiases[x] += -1 * step_mult
        for i in range(board.ydim):
            board.ROW_EN_tobe[i] = 0

        if colbiases[x] != dac_code_start:
            # if we don't end where we started we'll measure here
            #  just to get a nice loop
            colbiases[x] = dac_code_start
            board.setcoldacs(colbiases)
            board.event()

            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            for i in range(board.ydim):
                board.ROW_EN_tobe[i] = 1

            t.sleep(sleep_time)
            currentlist.append(
                (
                    board.adc_predict_voltage(np.array(board.retrievecurrents()))
                    - board.dac_calcvout(ref_code)
                )
                / board.pots
            )

    # we return these lists to plot
    return voltagelist, currentlist


def IVsweep(
    board,
    kernel,
    x,
    y,
    vstart,
    vend,
    step_mult,
    vgate,
    vref,
    backwards=False,
    configure=True,
):
    """
    The IVsweep function is designed to select an arbitrary device and do an IV sweep.
    It lets you select a kernel a column (x) or row (y) value.
    It lets you set a starting and end voltage.
    It lets you select what multiple of the DAC precision you would like to
     step through these biases.
    It lets you select a gate bias to apply to the device.
    It does not sweep gate bias.
    It does not, as this time, let you specify a number of clock cycles
     with which to program the device.

    It only supports single quadrant applications. the voltage should either be
     positive to positive or negative to negative.
    single quadrant sweep is enforced because crossing quadrants is degenerate.
    You would need to specify a reference bias on the transimpance amplifiers.
    """

    if vend * vstart < 0:  # this guarantueess single quadrant sweeps
        raise ValueError("No Negative numbers requires only single quadrant sweeps!")

    # this code converts the voltages into dac code.
    dac_code_start = board.dac_invertvout(abs(vstart))
    dac_code_end = board.dac_invertvout(abs(vend))
    gate_code = board.dac_invertvout(abs(vgate))
    ref_code = board.dac_invertvout(abs(vref))
    ground_code = board.dac_invertvout(abs(board.vground))

    # if you haven't selected the device, it will assert that device.
    # it selects the kern and then disables all the other col/rows.
    if configure:
        board.set_kernel(kernel)  # one of the 32 kernels is selected
        for i in range(board.xdim):
            board.COL_EN_tobe[i] = 0  # the columns are disabled
        for i in range(board.ydim):
            board.ROW_EN_tobe[i] = 0  # the rows are disabled

    # the row we want is selected
    board.COL_EN_tobe[x] = 1
    board.ROW_EN_tobe[y] = 1

    # we instantiate our lists
    gatebiases = []
    rowbiases = []
    colbiases = []

    # we start by giving everything zero
    for i in range(board.xdim):
        gatebiases.append(ground_code)
        colbiases.append(ground_code)
    for i in range(board.ydim):
        rowbiases.append(ground_code)

    # for our selected device, we bias it's gate
    gatebiases[x] = gate_code

    # we now tell the DACs to ground everything and bias our gate.
    board.setrefopamp(ref_code)
    board.setgatedacs(gatebiases)
    board.setcoldacs(colbiases)
    board.setrowdacs(rowbiases)

    # these store the IV curve
    currentlist = []
    voltagelist = []

    steps = (
        dac_code_end - dac_code_start
    ) // step_mult  # this is  how many steps we will take

    if backwards:
        # if we are in the negative valued region, we do a backward pass.
        # we will apply to rows and measure currents on columns
        board.config_backward_pass()
        rowbiases[y] = dac_code_start
        for i in range(steps):
            board.setrowdacs(rowbiases)
            # we set our bias and assert an event
            board.event()
            # we attach our voltage to the voltage list by converting the
            #  register value to a voltage
            voltagelist.append(
                -board.dac_calcvout(rowbiases[y]) + board.dac_calcvout(ref_code)
            )
            # we readout the ADC value, convert it to a voltage,
            #  and finally a current using the potentiometer value
            t.sleep(sleep_time)
            currentlist.append(
                -(
                    board.adc_predict_voltage(board.retrievecurrents()[x])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[x]
            )
            rowbiases[y] += 1 * step_mult

        rowbiases[y] = dac_code_end
        for i in range(steps):
            # we repeat what we did above, except now we are counting down!
            board.setrowdacs(rowbiases)
            board.event()
            voltagelist.append(
                -board.dac_calcvout(rowbiases[y]) + board.dac_calcvout(ref_code)
            )
            currentlist.append(
                -(
                    board.adc_predict_voltage(board.retrievecurrents()[x])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[x]
            )
            rowbiases[y] += -1 * step_mult

        if rowbiases[y] != dac_code_start:
            # if we don't end exactly at the start, we do a start voltage measurement.
            # It will close a nice loop
            rowbiases[y] = dac_code_start
            board.setrowdacs(rowbiases)
            board.event()
            voltagelist.append(
                -board.dac_calcvout(rowbiases[y]) + board.dac_calcvout(ref_code)
            )
            currentlist.append(
                -(
                    board.adc_predict_voltage(board.retrievecurrents()[x])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[x]
            )

    else:
        board.config_forward_pass()
        # since we are in the positive quadrant, we can specify a forward pass
        # we will apply to columns and measure currents on rows
        colbiases[x] = dac_code_start
        for i in range(steps):
            board.setcoldacs(colbiases)
            # we set our bias and assert an event
            board.event()
            # we attach our voltage to the voltage list by converting the
            #  register value to a voltage
            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            # we readout the ADC value, convert it to a voltage, and
            #  finally a current using the potentiometer value
            t.sleep(sleep_time)
            currentlist.append(
                (
                    board.adc_predict_voltage(board.retrievecurrents()[y])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[y]
            )
            colbiases[x] += 1 * step_mult

        colbiases[x] = dac_code_end
        for i in range(steps):
            # now we go in the opposite direction!
            board.setcoldacs(colbiases)
            board.event()
            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            currentlist.append(
                (
                    board.adc_predict_voltage(board.retrievecurrents()[y])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[y]
            )
            colbiases[x] += -1 * step_mult

        if colbiases[x] != dac_code_start:
            # if we don't end where we started we'll measure here
            #  just to get a nice loop
            colbiases[x] = dac_code_start
            board.setcoldacs(colbiases)
            board.event()
            voltagelist.append(
                board.dac_calcvout(colbiases[x]) - board.dac_calcvout(ref_code)
            )
            currentlist.append(
                (
                    board.adc_predict_voltage(board.retrievecurrents()[y])
                    - board.dac_calcvout(ref_code)
                )
                / board.pots[y]
            )

    # we return these lists to plot
    return voltagelist, currentlist


def sweep_IV(board, kernel, x, y, vcol, vrow, vgate, backwards=True, swfix_en=False):
    vstart = prm.vstart
    vref = prm.vref
    prm.vread - vstart

    col_code_start = board.dac_invertvout(abs(vstart))
    col_code_end = board.dac_invertvout(abs(vcol))
    row_code_start = board.dac_invertvout(abs(vstart))
    row_code_end = board.dac_invertvout(abs(vrow))  # 3.4
    gate_code_end = board.dac_invertvout(
        abs(vstart + 3.2)
    )  # 4.8 DAC can only provide upto 4.85xx so limiting to 4.8
    gate_code_fwd = board.dac_invertvout(abs(vgate))
    ref_code = board.dac_invertvout(abs(vref))
    ground_code = board.dac_invertvout(abs(board.vground))

    board.set_kernel(kernel, swfix_en=swfix_en)  # one of the 32 kernels is selected

    if prm.configure:
        for i in range(board.xdim):
            board.COL_EN_tobe[i] = 0  # the columns are disabled
        for i in range(board.ydim):
            board.ROW_EN_tobe[i] = 0  # the rows are disabled

    # the row and col we want is selected
    if (x == 13 or x == 14) and swfix_en:
        board.COL_EN_tobe[14] = 1
        board.COL_EN_tobe[13] = 1
    else:
        board.COL_EN_tobe[x] = 1
        board.ROW_EN_tobe[y] = 1

    currentlist = []
    voltagelist = []

    if backwards:
        sweep_inc = 20
        vtolerant = False
        hrw.init_dacs(ground_code, board, ref_code)
        # form function is used for backward sweep
        voltagelist, currentlist, status = hrw.form_device(
            col_code_start,
            row_code_end,
            gate_code_end,
            x,
            y,
            ground_code,
            board,
            prm,
            ref_code,
            sweep_inc,
            vtolerant,
            fast_mode=False,
        )

    else:
        sweep_inc = 10
        vtolerant = False
        # init_dacs(ground_code, board, ref_code)
        voltagelist, currentlist = hrw.fwd_sweep_serial(
            col_code_start,
            col_code_end,
            row_code_start,
            gate_code_fwd,
            gate_code_end,
            x,
            y,
            ground_code,
            board,
            ref_code,
            sweep_inc,
            vtolerant,
            fast_mode=False,
        )
    return voltagelist, currentlist


def heatmap_gen(board, prm, kernel, x, y, vgate, swfix_en=False):
    vstart = prm.vstart
    vref = prm.vref
    vread = prm.vread - vstart

    col_read_code = board.dac_invertvout(abs(vread + vstart))
    row_code_start = board.dac_invertvout(abs(vstart))
    gate_code_end = board.dac_invertvout(
        abs(vgate)
    )  # 4.8 DAC can only provide upto 4.85xx so limiting to 4.8
    ref_code = board.dac_invertvout(abs(vref))
    ground_code = board.dac_invertvout(abs(board.vground))

    board.set_kernel(kernel, swfix_en=swfix_en)  # one of the 32 kernels is selected

    if prm.configure:
        for i in range(board.xdim):
            board.COL_EN_tobe[i] = 0  # the columns are disabled
        for i in range(board.ydim):
            board.ROW_EN_tobe[i] = 0  # the rows are disabled

    # the row and col we want is selected
    # board.COL_EN_tobe[x]=1
    # board.COL_EN_tobe[y]=1

    if (x == 13 or x == 14) and swfix_en:
        board.COL_EN_tobe[14] = 1
        board.COL_EN_tobe[13] = 1
    else:
        board.COL_EN_tobe[x] = 1
    board.ROW_EN_tobe[y] = 1

    read_pulse_len = prm.read_pulse_len
    hrw.init_dacs(ground_code, board, ref_code)
    board.set_compliance_control(1)
    board.config_forward_pass()
    current = hrw.read_device_no_config(
        col_read_code,
        row_code_start,
        gate_code_end,
        x,
        y,
        read_pulse_len,
        ground_code,
        board,
        ref_code,
    )
    print("Current at 0.3v", current)

    return current
