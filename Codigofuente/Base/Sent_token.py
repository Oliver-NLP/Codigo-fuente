from Base.Token import Token  # Se importa la clase Token
from Base.metodos_utiles import condition_clean, condition_clean_stop
from collections.abc import Callable
import spacy


"""
    Es una lista de objetos tipo Token, la oración.
"""
class Sent_token():
    """
        Atributos de clase fijos para acelerar el proceso.
    """
    __slots__ = (
        'root', 'tokens', 'i', 'condition'
    )
   
    def __init__(self, sent_spacy: spacy.tokens.Span, condition: Callable) -> None:
        """
        Dependiendo de condition, cambia el valor de len en la oración, con condition_clean no toma en cuenta los signos
        de puntuación ni espacios en blanco con condition_clean_stop no toma en cuenta los signos de puntuación ni espacios
        en blanco ni los stopwords.
        Recibe una oración tokenizada por spaCy y el método condition, copia el atributo root y condition, genera los
        atributos para saber el id de cada oración en el documento y los Token de la oración.

        Arg:
            sent_spacy spacy.tokens.Span: slice de Tokens (oración tokenizada por spacy)

        Attributes:
            root (spacy.tokens.Span): Verbo raíz de la oración.
            tokens (list of Token): Lista de objetos Token en la oración.
            i (int): id único de la oración en el capítulo, se inicializa su identificador en None.
            condition (func): función de condiciones de limpieza del Token.
        """
        self.root = sent_spacy.root                    
        self.tokens = [Token(t) for t in sent_spacy]    
        self.i = None                                  
        self.condition = condition                      

    def __getitem__(self, start: int, end: int = None):
        """
        Permite obtener un Token en específico o una lista de Token consecutivos.

        Args:
            start (int): Entero positivo menor a la longitud de la oración (i.e. id del token en el documento) y
            ends (int, optional): Debe ser mayor que start y cumplir las mismas restricciones de este.
       
        Returns:
            Token or list of Token: Token o una lista de Token consecutivos sí ends es diferente de None.
        """
        if end == None:
            return self.tokens[start]
        else:
            start_ = self.tokens[start].i
            end_ = self.tokens[end].i
            return [x for x in self.tokens if x.i >= start_ and x.i <= end_]
   
    def __len__(self) -> int:
        """
        Devuelve la longitud de la oración (total de tokens) tomando en cuenta la condición de limpieza del token

        Returns:
            int: total de tokens en la oración tomando en cuenta la condición
        """
        return sum([1 for t in self.tokens if self.condition(t)])#not t.is_space and not t.is_punct])

    def __iter__(self):
        """
        Permite iterar sobre los tokens en la oración

        Yields:
            list of Token: tokens de la oración
        """
        return iter(self.tokens)
   
    def __repr__(self) -> str:
        """
        Devuelve la representación de la oración como cadena de texto

        Returns:
            str: cadena de texto con los textos de la oración
        """
        return " ".join([t.text for t in self.tokens if not t.is_space])