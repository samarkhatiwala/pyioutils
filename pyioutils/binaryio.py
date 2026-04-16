import numpy as np

# © 2026 Samar Khatiwala (samkat6@gmail.com), All Rights Reserved

def write_binary(fldFile, fld, prec=">f8", append=False, displayMsg=False):

# Function to write data to a binary file
# USAGE: write_binary(fldFile,fld,prec,[append=False],[displayMsg=False])
#  INPUTS:
#   fldFile: file name to write data to.
#   fld: numpy array(see below) to write to file.  
#   prec: precision of output data (default is big endian 64 bit float (">f8"); 
#         use ">i4" for big endian 32 bit integer)
#   append: optional flag indicating whether to append data to an existing file 
#           or to write to new file (the default)
#
# NOTE: Multi-dimensional numpy arrays are written in Fortran (column major) order

    if not append:
        mode = "wb"
        if displayMsg:
            print(f"Writing length {len(fld)} array to new file")

    else:
        mode = "ab"
        if displayMsg:
            print(f"Appending length {len(fld)} array to existing file")

    with open(fldFile, mode) as f:
        f.write(type_to_bytes(fld, prec, order='F'))


def read_binary(filename, dims=(), prec="f8", machineformat=">", iRec=None, recSize=None, numRecs=1, offsetBytes=0):

# Generic function for reading binary files
# USAGE: V=read_binary(file, [dims=()], [prec="f8"], [machineformat=">"], [iRec=None], [recSize=None], [numRecs=1], [offsetBytes=0])
#   The optional argument dims (a tuple) reshapes the data to shape=dims before returning. This is done in Fortran (column major) order.
#
#   If iRec and recSize are not given, the entire file is read, otherwise the function reads numRecs record(s) of length 
#   recSize (of data type given by prec) starting at record iRec (0-based indexing; the first record is 0). If numRecs is 
#   omitted, only 1 record is read. If numRecs=-1, all records (starting at iRec) are read.
#
#   The optional argument offsetBytes skips the first offsetBytes bytes before reading data. This is useful if the file has a header.
#
# NOTE: This function uses 0-based indexing (iRec starts at 0) and data are (optionally) reshaped using Fortran (column major) order.
  
    prec = machineformat + prec

    if "8" in prec:
      byteSize = 8
    elif "4" in prec:
      byteSize = 4
    else:
      raise ValueError('Unknown precision')
  
    if iRec is not None:
       if not recSize:
           raise ValueError('ERROR: iRec specified but recSize is not given or specified as 0!')
       readBytes = byteSize*numRecs*recSize
       if numRecs < 0:
           readBytes =  -1
       skipBytes = offsetBytes + byteSize*iRec*recSize
    else:
       readBytes =  -1
       skipBytes = offsetBytes

    with open(filename, "rb") as f:
        f.seek(skipBytes, 0)
        V = bytes_to_type(f.read(readBytes), prec)

    if len(dims)>1:
        V = np.reshape(V,dims,order='F')
        
    return V

def type_to_bytes(val, dtype, order='C'):

    return np.ascontiguousarray(val, dtype=dtype).tobytes(order=order)

def bytes_to_type(val, dtype):

    return np.frombuffer(val, dtype=dtype)

