import numpy as np
import h5py
from pathlib import Path

import pickle
import codecs

# © 2026 Samar Khatiwala (samkat6@gmail.com) and Jamie Carr, All Rights Reserved

class DotDict(dict):
    """dot.notation access to dictionary attributes"""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, d):
        return self.__dict__.update(d)

def remove_nones(d):
    """
    Recursively removes None types from dictionary for MATLAB compatibility
    """
    none_keys = []
    for k, v in d.items():
        if v is None:
            none_keys.append(k)
        if isinstance(v, dict):
            d[k] = remove_nones(v)

    for k in none_keys:
        del d[k]

    return d


def translate_type(d, from_, to_):
    """
    Translates values in dict types recursively
    """
    if isinstance(d, dict):
        for k, v in d.items():
            if type(v) == from_:
                d[k] = translate_type(v, from_, to_)

            if isinstance(v, list):
                for i, val in enumerate(v):
                    if type(val) == from_:
                        v[i] = translate_type(val, from_, to_)

    return to_(d)


def determine_numpy_type(x):
    try:
        # Try to make a numpy array
        return np.array(x).dtype
    except ValueError:
        # Data is ragged. Let's assume datatype homogeneity and get the first element.
        return determine_numpy_type(x[0])

# Note for using MPI
# mpi is a dictionary (DotDict) with fields:
# comm, rank, layout and glovalVars
# layout is a DotDict with fields: n (global size), nlocal_sizes (numpy array 
# of local sizes) and disp (numpy array of diplacements)
# globalVars is a list of variable names which should be treated as global (i.e., 
# the same on all processes; only rank 0 will write these)

def save(state, filename, savevars=None, mpi=None, skipvars=None, groupname=None, append=False, debug=False, comp_default=0):
    """
    Save state in a hdf5 file.
    """
    
    if Path(filename).suffix=='':
      filename=filename+".h5"

    save_state = {k: v for k, v in state.items()}
    save_state = remove_nones(save_state)
    save_state = translate_type(save_state, DotDict, dict)

    def pickle_val_to_group(group, k, v):
        pickle_bytes = pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL)
        b64 = codecs.encode(pickle_bytes, "base64").decode("utf-8")
        np_b64 = np.array(b64, dtype="S")
        string_dt = h5py.special_dtype(vlen=str)

        return group.create_dataset(k, data=np_b64, dtype=string_dt)

    def add_contents_to_group(group, contents, parentListName=None):
        # if we can't deal with a particular datatype, in principle we can
        # pickle it and store the binary data.

        for k, v in contents.items():
            if debug:
                print("Saving key", k)
                print("With val of type", type(v))

            if k == "__class__":
                continue

            if skipvars and k in skipvars:
                if debug: print(f"Skipping {k} since it is in skipvars")
                continue

            if isinstance(v, dict):
                new_group = group.create_group(k)
                if mpi is not None: mpi.comm.Barrier()
                add_contents_to_group(new_group, v)
                continue

            # list is inhomogeneous, save as dictionaries
            if isinstance(v, list):
                new_group = group.create_group(k)
                new_group.attrs["list_as_group"] = True
                list_dict = {str(i): e for i, e in enumerate(v)}
                if mpi is not None: mpi.comm.Barrier()
                # We need to keep track of the name of the list so we can identify global variables
                # when using parallel HDF5
                add_contents_to_group(new_group, list_dict, parentListName=k)
                continue

            if savevars:
                if parentListName:
                    if parentListName not in savevars:
                        if debug: print(f"Skipping {k} since parent list {parentListName} is not in savevars")
                        continue
                else:
                    if k not in savevars:
                        if debug: print(f"Skipping {k} since not in savevars")
                        continue

            dtype = determine_numpy_type(v)
            # deal with strings
            # Note: parallel HDF5 doesn't support variable length strings. We use a fixed size.
            #  e.g., https://discourse.julialang.org/t/write-a-string-with-parallel-hdf5/121025/2
            #        https://forum.hdfgroup.org/t/hdf5-doesnt-support-writing-vlens-with-parallel-i-o/4420
            if dtype.char in ["U", "S"]:
                # only for UTF-8, (i.e, default python strings)
                dt = h5py.string_dtype(encoding="utf-8")

                sz=1
                if isinstance(v, str):
                    utf_v = v.encode("utf-8")
                    dtype='S'+str(len(utf_v))
                elif isinstance(v, bytes):
                    utf_v = v
                    dtype='S'+str(len(utf_v))
                else:
                    utf_v = [e.encode("utf-8") if isinstance(e, str) else e for e in v]
                    dtype='S'+str(len(max(utf_v, key=len)))
                    sz=len(utf_v)
                    
                if mpi is None:
                  dataset = group.create_dataset(k, data=utf_v, dtype=dt)
                  dataset.attrs["is_string"] = True
                else:
                  if debug: print("String=",v," type=",dt," sz=",sz)
                  dataset = group.create_dataset(k, data='0', dtype=dtype)
                  dataset.attrs["is_string"] = True
                  mpi.comm.Barrier()
                  if mpi.rank==0:
                    dataset[()]=utf_v
                continue

            # let hdf5 deal with other types by default
            # Note: When using MPI, strings (above), scalars and variables in the list globalVars 
            #       are written by the root node only; others are assumed to be distributed variables 
            #       with their first dimension distributed across processes as per the data in 
            #       mpi.layout (n, nlocal_sizes and displ)
            try:
                comp_kwargs = {"compression": "gzip", "compression_opts": comp_default}
                if mpi is not None: comp_kwargs = {} # Switch off compression for MPI
                if np.isscalar(v):
                    comp_kwargs = {}
                if debug:
                  print("Saving key", k)
                  print("With val of type", type(v), "dtype=", dtype)
                if mpi is None:    
                  dataset = group.create_dataset(k, data=v, **comp_kwargs)
                else:
                  if np.isscalar(v):
                    if debug: print("variable ", k, " is scalar")
                    dataset = group.create_dataset(k, data=0., dtype=dtype, **comp_kwargs)
                    mpi.comm.Barrier()
                    if mpi.rank==0:
                      dataset[()]=v
                  else:
                    if debug: print(v.shape)
                    isGlobal=False
                    if mpi.globalVars:
                      if k in mpi.globalVars: isGlobal=True
                      if parentListName and parentListName in mpi.globalVars: isGlobal=True
                    if isGlobal:
                      sh=v.shape
                      if debug: print("variable ", k, " is global with shape ",sh)
                      dataset = group.create_dataset(k, sh, dtype=dtype, **comp_kwargs)
                      mpi.comm.Barrier()
                      if mpi.rank==0:
                        dataset[:]=v
                    else:
                      sh = list(v.shape) # tuples are immutable
#                     Note: We assume the data are distributed across ranks along the first axis
                      sh[0]=mpi.layout.n # global size
                      sh=tuple(sh)
                      if debug: print("variable ", k, " is MPI with shape ",sh)
                      if debug: print(sh)
                      dataset = group.create_dataset(k, sh, dtype=dtype, **comp_kwargs)
                      mpi.comm.Barrier()
                      iStart=mpi.layout.displ[mpi.rank]
                      iEnd=iStart+mpi.layout.nlocal_sizes[mpi.rank]
                      if debug: print("Writing slice with indices from ",iStart, " to ",iEnd)
                      dataset[iStart:iEnd]=v[:]
                    
            # if hdf5 failed to save, pickle it. (This breaks portability, so shouldn't happen!)
            except Exception as e:
                print("Unexpected fail to translate to HDF5, pickling instead.", k)
                print(v.dtype, e)
                # save arbitrary data by pickling it
                if mpi is not None: mpi.comm.Barrier()
                dataset = pickle_val_to_group(group, k, v)

            if mpi is not None: mpi.comm.Barrier()

    if append:
      mode="r+"
    else:
      mode="w"
    if mpi is None:
      if debug:
          print(f"Saving {filename}")
      f=h5py.File(f"{filename}", mode)
      if groupname:
        grp = f.create_group(groupname)
      else:
        grp = f
      add_contents_to_group(grp, save_state)
      f.close()
    else:
      if mpi.rank != 0: debug=False
      if debug:
          print(f"Saving {filename}")
      mpi.comm.Barrier()
      f = h5py.File(f"{filename}", mode, driver='mpio', comm=mpi.comm)
      if groupname:
        grp = f.create_group(groupname)
      else:
        grp = f
      add_contents_to_group(grp, save_state)
      f.close()
      mpi.comm.Barrier()

    if debug:  
      print(f"Saved {filename}")


def load(filename, loadvars=None, mpi=None, skipvars=None, groupname=None, debug=False):
    """
    Load state from hdf5 file
    """

    # NOTE: loadvars is somewhat fragile and tricky to use for complex, nested data structures. 
    # As currently implemented, to load a variable within a dictionary you must specify in loadvars 
    # the name of the 'top level' dictionary within which the variable of interest is nested. However, 
    # this also means that all other nested variables within that top level dictionary will be loaded 
    # (unless you explicitly exclude them with skipvars). Example: consider a file with top level 
    # dictionaries x and y, with x = {'a': 3, 'b': {'b1': [1,2,3], 'b2': np.zeros(5)}, 'c': 'a string'} 
    # and y = [np.ones(2),'d']. As implemented it is not possible, e.g., to load only 'b' or 'b2'. You 
    # must load 'x' (with loadvars=['x']) and all nested variables ('a', 'b', 'b1', 'b2', 'c').
    # This 'coarse grained' specification is not ideal but is at least fairly robust.
            
    if Path(filename).suffix=='':
      filename=filename+".h5"

    def add_from_group(group, group_is_list=False, parentListName=None):
        if group_is_list:
            if debug: print("group_is_list=",group.keys())
            state = [None for _ in range(len(group.keys()))]
        else:
            if debug: print(f"Initializing output dictionary for group {group}")
            state = {}

        if debug: print(f"Looping over group {group}")
        for key, val in group.items():
            
            if debug: print(f"Top of loop: key={key}, val={val}")
            
            if skipvars and key in skipvars:
                if debug: print(f"Skipping {key} since it is in skipvars")
                continue

            # This is ugly!
            if loadvars:
                if debug: print("loadvars has been specified")
                # Skip by default
                plnSkip = True
                keySkip = True
                if parentListName:
                    if parentListName not in loadvars:
                        if debug: print(f"Parent key of {key} not in loadvars")
                    else:
                        if debug: print(f"Parent key of {key} in loadvars")
                        plnSkip = False
                if key not in loadvars:
                    if debug: print(f"{key} not in loadvars")
                else:
                    if debug: print(f"{key} in loadvars")
                    keySkip = False

                # If both conditions are true we skip this variable
                if plnSkip and keySkip:
                    if debug: print(f"Skipping {key} since it or its parent is not in loadvars")
                    continue
                else:
                    if debug: print(f"Including {key}")

            if group_is_list:
                if debug: print("group_is_list parent=",parentListName," key=",key)
                key = int(key)

            if isinstance(val, h5py.Group):
                # The list_as_group attribute is set in the save function when a variable is a list
                list_as_group = val.attrs.get("list_as_group")
                # Inherit and pass parentListName
                if parentListName:
                  if debug: print(f"Inheriting parentListName={parentListName}")
                  pln = parentListName
                else:
                  pln = key
                if debug: print(f"list_as_group={list_as_group}, val={val}, parentListName={pln}")
                state[key] = add_from_group(val, group_is_list=list_as_group, parentListName=pln)

            if isinstance(val, h5py.Dataset):
                if debug: print(key," is h5py.Dataset=",val)
#               We finally have data to read!
#               Note: the attributes "is_string" and "is_pickled" are set in 
#               the save function.
                if val.attrs.get("is_string"):
                    data = val[()]
                    if isinstance(data, bytes):
                        data = data.decode("utf-8")
                    else:
                        data = np.char.decode(data.astype("S"), encoding="utf-8")
                elif val.attrs.get("is_pickled"):
                    data = pickle.loads(codecs.decode(data, "base64"))
                else:
                    if val.shape==(): # scalar
                        data = val[()]
                        if np.isscalar(data) and type(data).__module__ == np.__name__:
                            data = data.item()
                    else: # array
                        if mpi is None:
                            data = val[()]
                        else:
                            isGlobal=False
                            if mpi.globalVars:
                                if key in mpi.globalVars: isGlobal=True
                                if parentListName and parentListName in mpi.globalVars: isGlobal=True
                            if isGlobal:    
                                if debug: print("variable ", key, " is global")
                                data = val[()]
                            else:
                               if debug: print("variable ", key, " is MPI")
                               iStart=mpi.layout.displ[mpi.rank]
                               iEnd=iStart+mpi.layout.nlocal_sizes[mpi.rank]
                               data=val[iStart:iEnd]
                state[key] = data
        return state

    if mpi is None:
      if debug: print(f"Loading {filename}")
      f = h5py.File(f"{filename}", "r")
      if groupname:
        if groupname in f:
          grp = f[groupname]
        else:
          if debug: print(f"Group {groupname} not found")
          f.close()
          return None
      else:
        grp = f
      load_state = add_from_group(grp)
      f.close()
    else:
      if mpi.rank != 0: debug=False
      if debug: print(f"Loading {filename}")
      mpi.comm.Barrier()
      f = h5py.File(f"{filename}", "r", driver='mpio', comm=mpi.comm)
      if groupname:
        if groupname in f:
          grp = f[groupname]
        else:
          if debug: print(f"Group {groupname} not found")
          f.close()
          return None
      else:
        grp = f
      load_state = add_from_group(grp)
      f.close()

    load_state = translate_type(load_state, dict, DotDict)
    if mpi is not None: mpi.comm.Barrier()
    return load_state

