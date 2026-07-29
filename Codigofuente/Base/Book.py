import re                                                           # Uso de expresiones regulares
from Base.Chapter import Chapter                                         # Clase Chapter
from Base.metodos_utiles import condition_clean, condition_clean_stop    # Funciones de diferentes condiciones
import spacy                                                        # Procesamiento del lenguaje natural
from collections.abc import Callable                                


nlp = spacy.load('en_core_web_md')          # Carga del modelo mediano en idioma inglés de spacy


class Book():
    """
    Novela procesada, tokenizada y etiquetada.
    """
    def __init__(self, root_book: str, condition: Callable):
        """
        Dependiendo de "condition (func)", cambia el valor de len en la oración, con condition_clean no toma en cuenta los signos
        de puntuación ni espacios en blanco, con condition_clean_stop no toma en cuenta los stopwords además de las condiciones de
        condition_clean recibe "root_book (str)" que es la ruta al archivo txt de la novela, y "condition (func)".

        Args:
            root_book (str): Ruta del archivo .txt de una novela.
            condition (func): Condición de limpieza del Token.

        Attributes:
            chapters (list of Chapter): Lista con los capítulos de la novela.
            name_novel (str): Nombre de la novela.
        """
        self.chapters = []                                    
        self.name_novel = root_book.split('.')[-3]              
        chapters_ = self.prepare_text_in_chapters(root_book)
        for e, chap in enumerate(chapters_):
            doc = nlp(chap)                                     # Procesamiento del lenguaje natural al capítulo usando el modelo de spaCy
            self.chapters.append(Chapter(doc, e, condition))    # Chapter: e-ésimo capítulo de la novela


    def __iter__(self):
        """
        Permite iterar sobre los capítulos de la novela.

        Returns:
            list of Chapter: Capítulos en la novela.
        """
        return iter(self.chapters)        


    def __len__(self) -> int:
        """
        Devuelve el total de capítulos de la novela.

        Returns:
            int: Total de capítulos.
        """
        return len(self.chapters)
   
    def __repr__(self) -> str:
        """
        Devuelve la representación del libro con el nombre de la novela y el total de capítulos.
       
        Returns:
            str: Nombre de la novela y total de capítulos.
        """
        return f'libro: {self.name_novel}, capítulos: {len(self.chapters)}'
   
    def read_file(self, path: str) -> str:
        """
        Lee un archivo y lo devuelve en minúsculas quitando espacios en blanco extras

        Args:
            path (str): Ruta del archivo txt que contiene la novela.

        Returns:
            str: Novela en cadena de texto.
        """
        with open(path, 'r', encoding="utf-8") as f:
            return f.read().lower().strip()


    def clean_text(self, text: str) -> str:
        """
        Devuelve el mismo texto eliminando saltos de línea, carácteres invisibles y unicode raros.

        Args:
            text (str): Texto original en cadena de la novela.

        Returns:
            str: Texto en limpio de la novela.
        """
        return re.sub(r'[\n\r\u2028\u2029\ufff0-\uffff\ufeff]+', ' ', text).strip()


    def separate_punctuation(self, text: str) -> str:
        """
        Devuelve el texto separando los signos de puntuación de las palabras a excepción del apóstrofe (')

        Args:
            text (str): Texto en limpio de la novela.

        Returns:
            str: Texto con signos de puntuación separado de las palabras (texto preprocesado).
        """
        return re.sub(r"([^\w\s'])", r' \1 ', text)


    def text_in_chapters(self, clean_text: str) -> list:
        """
        Devuelve el texto separado por capítulos, haciendo un split a la marca (####) de final de capítulo.

        Args:
            clean_text (str): Texto de la novela ya con la limpieza de carácteres y con los signos de puntuación separado de las palabras.
       
        Returns:
            list of str: Lista con los textos preprocesados de cada capítulo en la novela.
        """
        chapts = clean_text.split('####')
        return [self.separate_punctuation(t.strip()) for t in chapts]


    def prepare_text_in_chapters(self, root_book: str) -> list:
        """
        Lee el archivo de texto de una novela, le aplica todo el preprocesamiento y devuelve un la novela en capítulos.
       
        Args:
            root_book (str): Ruta del archivo de la novela en formato txt.
       
        Returns:
            list of str: Lista de capítulos en la novela con el texto ya preprocesado.
        """
        novel = self.read_file(root_book)
        return self.text_in_chapters(self.clean_text(novel))