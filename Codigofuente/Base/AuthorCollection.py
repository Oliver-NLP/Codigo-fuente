from Base.Book import Book
import os
import numpy as np
from Base.metodos_utiles import list_path_text, condition_clean, condition_clean_stop
from collections.abc import Callable


class AuthorCollection():
    """
    Pasando la ruta de la carpeta con los archivos .txt de las novelas de autor a analizar, realiza el preprocesamiento
    y el procesamiento de lenguaje natural a cada novela. Encuentra el nombre de la novela, fecha de publicación, edad de la
    autora para cada ruta de archivo y genera un atributo con el nombre de cada novela.
    """
   
    def __init__(self, autor_path_novels: list, author: str, birth: int, condition: Callable):
        """
        Dependiendo de "condition (func)", cambia el valor de len en la oración, con condition_clean no toma en cuenta los signos
        de puntuación ni espacios en blanco con condition_clean_stop no toma en cuenta los signos de puntuación ni espacios en blanco
        ni las stopwords.

        Args:
            autor_path_novels (list of str): Lista con las rutas de las novelas.
            author (str): Nombre del autor de las obras.
            birth (int): Fecha de nacimiento.
            condition (func): Condición de evaluación del texto.  en autor_path_novels.

        Attributes:
            mynovels (list of str): Nombres de las novelas ordenadas cronológicamente.
            publish_n (list of int): Fecha de publicación de las novelas ordenadas cronológicamente.
            author (str): Nombre del autor.
            birth (int): Fecha de nacimiento del autor.
            ages (list of int): Edad del autor a la fecha de publicación.
            + M atributos (Book): con las M novelas de autor.
        """
        path_novels = list_path_text(autor_path_novels)
        #Dado que las rutas vienen con un formato "Id_único.novela.fecha_pub",
        temp = [p.split('.') for p in path_novels]        
        self.mynovels = [p[-3].replace(",", '').replace("'", '_').replace(' ', '_') for p in temp]  
        self.publish_n = [int(p[-2]) for p in temp]                                                  
        self.author = author                                                                        
        self.birth = birth                                                                        
        self.ages = np.array(self.publish_n) - self.birth                        
        for e, p in enumerate(path_novels):
            # Atributo de la e-ésima novela del autor            
            setattr(self, self.mynovels[e], Book(p, condition))              
            # Informe al usuario sobre el término del procesamiento de la e-ésima novela.
            print(f'Se completo el tokenizado y etiquetado de la novela {p.split(".")[-3]} del autor {author}')
       
    def __iter__(self):
        """
        Permite iterar sobre las novelas del autor.

        Yields:
            list of Book: Novelas del autor.
        """
        return iter(self.mynovels)        


    def __len__(self):
        """
        Devuelve el total de novelas del autor.

        Returns:
            int: Total de novelas.
        """
        return len(self.mynovels)
       
    def __repr__(self):
        """
        Devuelve la representación de la obra con el nombre del autor y el nombre de sus novelas

        Returns:
            str: Nombre del autor y el nombre de sus novelas.
        """
        return f'Autor: {self.author}, novelas: {self.mynovels}'