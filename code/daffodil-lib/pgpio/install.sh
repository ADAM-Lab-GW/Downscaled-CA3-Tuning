#!/bin/bash

# make sure to run this as superuser

# Compile pgpio-lib as position independent code
cd ./pgpio-lib/
gcc -c -fPIC pgpio-lib.c

# Copy over files to /usr/include
cp pgpio-lib.h /usr/include/
cp pgpio-lib.c /usr/include/
cp pgpio-lib.o /usr/include/

# Create shared library object, move to /usr/lib
gcc -shared -o libpgpio.so /usr/include/pgpio-lib.o
mv libpgpio.so /usr/lib/

# Set appropriate rw accessess
chmod 755 /usr/include/pgpio-lib.o
chmod 755 /usr/include/pgpio-lib.c
chmod 644 /usr/include/pgpio-lib.h

# Cleanup
rm ./pgpio-lib.o

# Refresh config for gcc compiler
cd /usr/lib/
ldconfig