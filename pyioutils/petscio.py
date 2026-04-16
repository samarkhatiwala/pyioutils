import numpy as np
import os
from pyioutils.binaryio import type_to_bytes, bytes_to_type

# © 2026 Samar Khatiwala (samkat6@gmail.com), All Rights Reserved

# NOTE: these routines use 0-based indexing

VEC_FILE_COOKIE = 1211214
MAT_FILE_COOKIE = 1211216

def getPetscBinVecFileStats(filename):
    with open(filename, "rb") as f:
        cookie = bytes_to_type(f.read(4), ">i4")[0]
        if cookie != VEC_FILE_COOKIE:
            raise ValueError("ERROR: Not a petsc vector file")

        vecLength = bytes_to_type(f.read(4), ">i4")[0]

        f.seek(0, os.SEEK_END)
        numBytes = f.tell()
        numVecs = numBytes // (vecLength * 8 + 4 * 2)

    return vecLength, numVecs, numBytes

def writePetscBinVec(filename, X, append=0, startRec=0, displayMsg=False):

    # NOTE: X can either be a 1-d numpy array or a list of 1-d arrays. To write 
    # multiple vectors, pass them as a list.
    
    skipBytes = 0
    
    if isinstance(X,list):
      nv = len(X)
      if np.any(np.array([__ndims(X[i]) for i in range(nv)]) > 1):
          raise ValueError("ERROR: At least one of the vectors in list X is multi-dimensional; to write multiple vectors put them in a list. This behavior may change in future.")
      nx = X[0].shape[0]
      if np.any(np.array([X[i].shape[0] for i in range(nv)]) != nx):
          raise ValueError("ERROR: All arrays in list X must have the same length.")
    else:
      if __ndims(X) > 1:
          raise ValueError("ERROR: X is multi-dimensional; to write multiple vectors put them in a list. This behavior may change in future.")
      nv = 1
      nx = X.shape[0]
    
    if append == 0:
        if startRec != 0:
            print(
                "Warning: Starting record has been specified and is > 0. Ignoring this parameter."
            )

        mode = "wb"
        if displayMsg:
            print(f"Writing {nv} vectors to new file {filename}")

    elif append == 1:
        vecLength, numVecs, _ = getPetscBinVecFileStats(filename)

        if vecLength != nx:
            raise ValueError("Record length in existing file does not match vector length!")

        mode = "ab"
        if displayMsg:
            print(f"Appending {nv} vectors to existing file {filename}")

    elif append == 2:
        vecLength, numVecs, _ = getPetscBinVecFileStats(filename)
        
        if (startRec + nv > numVecs):
            raise ValueError("Inserted vectors will exceed current number of vectors in the file!")

        if vecLength != nx:
            raise ValueError("Record length in existing file does not match vector length!")

        mode = "r+b"
        skipBytes = (8 * vecLength + 4 * 2) * startRec

        if displayMsg:
            print(f"Inserting {nv} vectors into existing file {filename}")

    else:
        raise ValueError("Unknown append option")

    with open(filename, mode) as f:
        if skipBytes:
            f.seek(skipBytes)

        if nv==1:
          f.write(type_to_bytes(VEC_FILE_COOKIE, ">i4"))
          f.write(type_to_bytes(nx, ">i4"))
          f.write(type_to_bytes(X, ">f8"))
        else:        
          for it in range(nv):
            f.write(type_to_bytes(VEC_FILE_COOKIE, ">i4"))
            f.write(type_to_bytes(nx, ">i4"))
            f.write(type_to_bytes(X[it], ">f8"))

def readPetscBinVec(filename, nRec=1, startRec=0, displayMsg=False):

    # NOTE: This function returns multiple vectors as a list of 1-d numpy arrays rather than a 
    # multi dimensional array. This is in contrast to the Matlab version.
    
    vecLength, numVecs, _ = getPetscBinVecFileStats(filename)

    if nRec < 0:
        if startRec >= 0:
            nRec = numVecs - startRec
        else:
            startRec = 0
            nRec = numVecs
    else:
        if startRec < 0:
            startRec = numVecs - nRec

    if nRec > numVecs or nRec + startRec > numVecs:
        err = f"ERROR: number of vectors to be read exceeds maximum of {numVecs}"
        raise ValueError(err)

    if startRec >= numVecs:
        err = f"ERROR: starting record exceeds maximum of {numVecs}"
        raise ValueError(err)

    with open(filename, "rb") as f:
        nRead = 0
        skipBytes = (8 * vecLength + 4 * 2) * startRec
        f.seek(skipBytes, 0)
        if nRec==1:
          v = __read_one_vector(f)
          nRead += 1
        else:        
          v = [[] for _ in range(nRec)]        
          for it in range(nRec):
            v[it] = __read_one_vector(f)
            nRead += 1

    if displayMsg:
        print(f"Number of records read: {nRead}")

    return v

def writePetscBinMat(filename, A, append=False, displayMsg=False):

    # Write a scipy CSC format matrix to a PETSc format file
    
    from scipy.sparse import csc_matrix
    
    if not isinstance(A,csc_matrix):
        raise ValueError(
            f"Matrix is of wrong type {type(A)}. Must be of type scipy.sparse csc_matrix"
        )
    
    if not append:
        mode = "wb"
        if displayMsg:
            print(f"Writing matrix to new file {filename}")

    elif append:
        mode = "ab"
        if displayMsg:
            print(f"Appending matrix to existing file {filename}")

    M,N = A.shape
    nnz = len(A.data)
    # scipy transpose on a CSC matrix returns a CSR format matrix with the exact same 
    # data, indices, indptr as the original matrix! This is fast since only the interpretation 
    # and/or format type need to be changed but that is not what we want. We force conversion 
    # below which is slower but what we want.
    At=A.transpose().asformat(format='csc')
    nnzrow=np.diff(At.indptr)
    
    with open(filename, mode) as f:
        f.write(type_to_bytes(MAT_FILE_COOKIE, ">i4"))
        f.write(type_to_bytes(M, ">i4"))
        f.write(type_to_bytes(N, ">i4"))
        f.write(type_to_bytes(nnz, ">i4"))
        f.write(type_to_bytes(nnzrow, ">i4"))
        f.write(type_to_bytes(At.indices, ">i4"))
        f.write(type_to_bytes(At.data, ">f8"))

def __read_one_vector(f):
    cookie = bytes_to_type(f.read(4), ">i4")[0]
    if not cookie:
        raise ValueError("ERROR: End of file reached!")

    if cookie != VEC_FILE_COOKIE:
        raise ValueError("ERROR: Not a petsc vector file")

    vecLength = bytes_to_type(f.read(4), ">i4")[0]
    return bytes_to_type(f.read(vecLength * 8), ">f8")

def __ndims(x):
    # Figure out correct number of dimensions treating arrays of shape (n,1) as 1-d, 
    # which are considered 2-d by numpy
    if x.ndim != 2:
      return x.ndim
    else:
      return 2 if x.shape[1] > 1 else 1
