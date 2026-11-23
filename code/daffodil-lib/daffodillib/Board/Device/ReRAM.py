"""
October 2020
Brian Hoskins
ReRAM API for Daffodil Board
Simulates a linear device conductance model

"""


def gatecurrent(vg, vt):
    """
    This is a toy cutoff function to simulate the behavior of a transistor in
    this ReRAM Array

    Args:
        vg: Gate Voltage
        vt: Threshold voltage

    Return
        (int, float): Tuple of (change, icurrent) where the change is +1,
            0, or -1 change in conductance. The icurrent is the current going
            through the device
    """
    if vg > 5:
        # Defined by the manufacturer. You cannot apply more than 3.3Volts
        raise ValueError()
    if vg <= vt:
        # If you are below threshold you don't get any current
        return 0
    else:
        # above the threshold you get current. the maximum is about 4 mA
        return 4000 * (vg - vt) ** 2 / (3 - vt) ** 2


def voltageevent(vg, vt, vwrite, vcol, vrow, gdevice, activ, deltaG):
    """
    This function calculates the current through a 1T-1R model device

    Args:
        vg: Gate Voltage
        vt: threshold voltage
        vwrite: voltage required to change conductance
        vcol: column voltage
        vrow: row voltage
        gdevice: conductance of device
        activ: Set to 0 if the device is not selected

    Returns:
        (int, float): Tuple of (change, icurrent) where the change is +1,
            0, or -1 change in conductance. The icurrent is the current going
            through the device
    """
    debug = False
    if activ == 0:  # this checks if the device is selcted
        return 0, 0

    # use the voltage to guess what the device is based on the conductance
    icurrent = (vcol - vrow) * gdevice

    if icurrent == 0 or vg - min(vcol, vrow) < vt:
        # if there's no current just go home
        # print('current is zero')
        return 0, 0

    # we use the gatecurrent function to check what the max current allowed
    #  is from the transistor
    currentlimit = gatecurrent(vg - min(vcol, vrow), vt)

    if abs(icurrent) > currentlimit:
        # if we're above the limit we just use the limit current
        # we make sure to copy the sign
        icurrent = currentlimit * icurrent / abs(icurrent)

    if debug and abs(icurrent / gdevice) >= vwrite:
        print(f"i={icurrent:0.3f}\tgdev={gdevice:0.1f}\tvdev={icurrent/gdevice:0.3f}")
    if icurrent / gdevice <= -vwrite:
        # here we measure the voltage across the device
        # in this case, we return that we should add one to the conductance
        #  and the current
        if debug:
            print("SET DETECTED")
        return deltaG, icurrent

    elif icurrent / gdevice >= vwrite:
        # otherwise we reduce the conductance by one and return the current
        if debug:
            print("RESET DETECTED")
        return -deltaG, icurrent
    else:
        # we can also just return the current and leave conductance the same
        return 0, icurrent


class ReRAM:
    """
    This is the ReRAM Class. It's most important characteristic is that you
    can select a kernel and specify voltages on the rows and the columns.
    When you apply an event to the ReRAM system, it will respond to the those
    voltages. It will respond by
    a) changeing the device state and
    b) producing currents.

    For easier debug, you can pass smaller lists of voltages. It will default
    to the first few rows/columns. Others will automatically be zero.

    The event definition can be augmented more. Probably the most important
    thing to add is TIME, or pulse width, to specify how long voltages are
    applied.

    This class is currently modeled in a pseudo-physical way. It assumes
    certain properties of the 1T-1R array, namely it is possible to select one
    device and you never have complete leakage paths.

    This would not work with a passive array or a different transistor array.
    For these, you would need a spice model. If your spice model class however
    specifies input voltages and output currents, it could comply with the
    ReRAM model class definition.
    """

    def __init__(
        self,
        numkernel=32,
        xdim=25,
        ydim=25,
        vt=0.7,
        vwrite=0.75,
        resetG=40,
        setG=70,
        numStates=31,
    ):
        self.vt = vt  # this is the threshold of the transistors

        self.numkernel = numkernel  # number of kernels in the array
        self.kernelxdim = xdim  # column dimension of a kernel
        self.kernelydim = ydim  # row dimension of a current

        self.rowcurrents = []  # initialize lists of row currents
        self.columncurrents = []  # initialize lists of column currents

        self.rowvoltages = []  # initlaize lists of row voltages
        self.columnvoltages = []  # initialize lists of column voltages
        self.gatevoltages = []  # initialize lists of gate voltages

        self.selectedkernel = 0  # the default kernel is 0

        self.currentscale = 10**6  # to compensate for DPOT resistance
        # compatibility with this RRAM model
        self.vwrite = vwrite

        for i in range(xdim):  # inititialze with zero bias
            self.columncurrents.append(0)
            self.columnvoltages.append(0)
            self.gatevoltages.append(0)
        for i in range(ydim):
            self.rowcurrents.append(0)
            self.rowvoltages.append(0)

        self.all_kernels = []  # initialize the kernen list

        for i in range(self.numkernel):
            # initialize the kernel class
            #  we have now created the actual memory array.
            self.all_kernels.append(
                self.kernel(
                    self.kernelxdim,
                    self.kernelydim,
                    self.vt,
                    self.vwrite,
                    resetG=resetG,
                    setG=setG,
                    numStates=numStates,
                )
            )

        self.name = "ReRAM"

    def updaterowvoltages(self, values):
        """
        Write what the row voltages will be during an event
        """
        for i in range(self.kernelydim):
            self.rowvoltages[i] = 0
        for i in range(len(values)):
            self.rowvoltages[i] = values[i]

    def selectkernel(self, value):
        """
        this function lets you select a kernel. They are ordered from 1 to N
        0-32 CA1, MSB, LSB, CA0, RA1, R0 The kernel can also be represented
        as a bit string based on the TTL command that asserts the kernel from
        the FPGA.
        """
        if value not in range(self.numkernel):
            raise ValueError()
        self.selectedkernel = value

    def retrievekernel(self, value):
        """you can ask what kernel you're using"""
        return self.all_kernels[self.selectedkernel].kern

    def updatecolumnvoltages(self, values):
        """Write what the column voltages will be during an event"""
        for i in range(self.kernelxdim):
            self.columnvoltages[i] = 0
        for i in range(len(values)):
            self.columnvoltages[i] = values[i]

    def updategatevoltages(self, values):
        """Write what the update gate voltages will be during an event"""
        for i in range(self.kernelxdim):
            self.gatevoltages[i] = 0
        for i in range(len(values)):
            self.gatevoltages[i] = values[i]

    def event(self, colactiv, rowactiv):
        """
        This function has all the action. It uses the applied biases to decide
        the change in states and the generated currents.

        Note:
            the current returned is the current of the PREVIOUS state,
            not the END state of the event.
        """
        self.columncurrents, self.rowcurrents = self.all_kernels[
            self.selectedkernel
        ].biasupdate(
            self.gatevoltages, self.columnvoltages, self.rowvoltages, colactiv, rowactiv
        )

    class kernel:
        """
        The kernel class contains the actual device physics, along with the
        above definition functions in the ReRAM file. When you pass the
        voltages to the individual devices, you get current generation and
        conductance changes.

        If you want to model a different device start here. You could use, for
        example, jump tables or other physics based models.

        This model implicitly assumes conductanes are represented in
        microsiemens and currents therefore in microamps.
        """

        def __init__(
            self,
            xdim=25,
            ydim=25,
            vt=0.7,
            vwrite=0.75,
            resetG=40,
            setG=70,
            numStates=31,
        ):
            self.kern = []  # initialize the list of weights
            self.xdim = xdim  # column dimension
            self.ydim = ydim  # row dimension
            self.vt = vt  # threshold bias of transistors
            self.vwrite = vwrite  # minimum voltage to change conductance

            self.resetG = resetG  # reset conductance
            self.setG = setG  # set conductance
            self.deltaG = (setG - resetG) / (numStates - 1)  # conductance increments
            # -1 because we are included the bounds

            for i in range(xdim):
                self.kern.append([])
                for j in range(ydim):
                    # this initliazes the kernel to reset conductance.
                    # In our mathematical system, 1 microsiemen is
                    #  dimensionless.
                    self.kern[i].append(self.resetG)

        def biasupdate(
            self, gatevoltages, columnvoltages, rowvoltages, colactiv, rowactiv
        ):
            debug = False
            # initliaze lists of values for row and column currents
            rowcurrents = []
            columncurrents = []

            # initialize placeholder variable for whether or not to change
            #  a device conductance
            update = 0

            # a variable for integrating currents in a row or column.
            current = 0

            for i in range(self.xdim):
                # we initliaze everything to have zero current
                columncurrents.append(0)
            for i in range(self.ydim):
                rowcurrents.append(0)

            for i in range(len(gatevoltages)):
                # we now do a loop over all devices
                for j in range(len(rowvoltages)):
                    # this voltage event funcitno is used to do calculate
                    # currents and determine whether or not to update a device
                    # depending on direction of current flow.

                    # Positive current flow is defined as current flowing from
                    # columns to rows.

                    # the device polarity determines whether this increases or
                    # decreases doncutance.

                    # an important values are the colactiv and rowactiv
                    # functions. They are used to specify if a given row or
                    # column is floating.
                    # in our case, for this chip, floating gates are
                    # automatically grounded. Floating rows are still floating.
                    # if we biased a gate without applying voltage to a column
                    # it would wreak havoc and create leakage only solvable
                    # with a spice model.
                    update, current = voltageevent(
                        gatevoltages[i],
                        self.vt,
                        self.vwrite,
                        columnvoltages[i],
                        rowvoltages[j],
                        self.kern[i][j],
                        colactiv[i] * rowactiv[j],
                        self.deltaG,
                    )

                    # if there is enough voltage across the device,
                    #  it will update.
                    self.kern[i][j] += update
                    if debug and update != 0:
                        print(f"UPDATE {update}\tKERN {self.kern[i][j]}")

                    # this next code block helps deal with the zero edge case.
                    # 0 conductance is impossible and can lead to division by
                    # zero issues. We set the abosolute minimum as
                    #  0.1 microsiemens
                    # since we limit all steps sizes to be +/- 1 microsiemen,
                    # we also dealwith the 1.1 microsiemen edge case.

                    if self.kern[i][j] < self.resetG:
                        self.kern[i][j] = self.resetG
                    if self.kern[i][j] > self.setG:
                        self.kern[i][j] = self.setG

                    # here we integrate the currents
                    columncurrents[i] += current
                    rowcurrents[j] += current

            return columncurrents, rowcurrents  # we return the currents
