import os
import numpy as np
from Base.Token import Token

def list_path_text(path: str, ends:str ='.txt'):
    """
    Devuelve las rutas de los archivos con terminación .txt (novelas).

    Args:
        path (str): Ruta de la carpeta con los archivos a analizar.
        ends (str, optional): Terminación de los archivos que se desea filtrar, predeterminado .txt.
   
    Returns:
        list of str: Lista con las rutas de los archivos txt ordenados.
    """
    list_paths = [x for x in os.listdir(path) if x.endswith(ends)]
    idx_sort = np.argsort([int(x.split('.')[0]) for x in list_paths])
    paths = [list_paths[x] for x in idx_sort]
    return [path_novel(path, p) for p in paths]

def path_novel(root_path, novel_file):
    """
    Une dos cadenas para formar una ruta de archivo.

    Args:
        root_path (str): Ruta de la carpeta.
        novel_file (str): Nombre del archivo en la carpeta.
   
    Returns:
        str: Ruta del archivo.
    """
    return os.path.join(root_path, novel_file)


def conditions_req(token: Token, conditions: tuple):
    """
    Devuelve True sí el token cumple con las condiciones solicitadas, False en caso contrario (eoc).

    Args:
        token (Token): token a evaluar en las condiciones.
        conditions (tuple): condiciones en forma de tupla: (atributo del Token, valor esperado de la condición).

    Returns:
        bool: True sí el token cumple con las condiciones solicitadas, False eoc.
    """
    return all(getattr(token, att) == expected for att, expected in conditions)

"""
                           ******* Funciones condition **********
"""
def condition_clean(token: Token):
    """
    Devuelve True sí el token NO es un signo de puntuación o espacios en blanco.

    Args:
        token (Token): token a evaluar.

    Returns:
        bool: True sí el token no es un signo de puntuación o espacios en blanco, False eoc.
    """
    return conditions_req(token, [('is_punct', False), ('is_space', False)])


def condition_clean_stop(token: Token):
    """
    Devuelve True sí el token NO es un signo de puntuación o espacio en blanco o una stopword.

    Args:
        token (Token): token a evaluar.
   
    Returns:
        bool: True sí el token NO es un signo de puntuación o espacio en blanco o una stopword, False eoc.
    """
    return conditions_req(token, [('is_punct', False), ('is_space', False), ('is_stop', False)])