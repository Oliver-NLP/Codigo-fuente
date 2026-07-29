from Base.Sent_token import Sent_token
from Base.metodos_utiles import condition_clean, condition_clean_stop
from collections.abc import Callable
import spacy
from Base.Token import Token


class Chapter():
    """
    Contiene tantas listas como oraciones tenga el capítulo, estas listas son objetos Sent_token
    """
    def __init__(self, doc: spacy.tokens.Doc, num_chap: int, condition: Callable) -> None:
        """
        Dependiendo de "condition (func)", cambia el valor de len en la oración, con condition_clean no toma en cuenta los signos de puntuación ni espacios en blanco
        con condition_clean_stop no toma en cuenta los signos de puntuación ni espacios en blanco ni los stopwords.
        Contiene las oraciones del capítulo

        Args:    
            doc (spacy.tokens.Doc): procesamiento del lenguaje natural de la novela hecho con spaCy.
            num_chap (int): Número de capítulo en la novela.
            condition (func): Función de condición de limpieza del texto.

        Attributes:
            num_chap (int): Número de capítulo en la novela.
            sents (list of Sent_token): oraciones ya tokenizadas y etiquetadas.
            Sent_token.i (int): Actualiza el valor del id de la oración dentro del capítulo.
            Token.dd (int): Actualiza el calor de la distancia de dependencia (DD) del Token en la oración.
        """
        self.num_chap = num_chap                                            
        self.sents = [Sent_token(sent, condition) for sent in doc.sents]    
        for e, sent in enumerate(self.sents):
            sent.i = e                                                      # Actualiza id de la oración en el capítulo
            for token in sent:
                if not token.is_space and not token.is_punct:
                    token.dd = self.dd_token(doc, token)                    # Actualiza DD

    def __iter__(self):
        """
        Permite iterar sobre las oraciones en el capítulo.

        Yields:
            list of Sent_token: oraciones en el capítulo.
        """
        return iter(self.sents)

    def __getitem__(self, start: int, end: int = None):
        """  
        Permite obtener una oración en específico o una lista de oraciones consecutivas

        Args:
            start (int): Id de la oración en el capítulo
            ends (int, optional): Debe ser mayor a start y menor al número máximo de oraciones en el capítulo.
       
        Returns:
            Sent_token or list of Sent_token: oración ó lista de oraciones consecutivas
        """
        if end == None:
            return self.sents[start]
        else:
            start_ = self.sents[start].i
            end_ = self.sents[end].i
            return [x for x in self.sents if x.i>= start_ and x.i<=end_]
   
    def __len__(self) -> int:
        """
        Devuelve el total de oraciones en el capítulo.

        Returns:
            int: Total de oraciones en el capítulo.
        """
        return len(self.sents)

    def __repr__(self) -> str:
        """
        Devuelve la representación del capítulo como una cadena que tiene el número de capítulo y el total de oraciones en él.

        Returns:
            str: Número de capítulo y total de oraciones.
        """
        return f'Capítulo {self.num_chap+1},  oraciones: {len(self.sents)}'

    def dd_token(self, doc: spacy.tokens.Doc, token: Token) -> int:
        """
        Obtiene la distancia de dependencia de  token a su gobernante.

        Args:
            doc (spacy.tokens.Doc): documento tokenizado por spaCy
            token (Token): token de la clase Token
           
        Returns:
            int: DD del Token ignorando los tokens que son signos de puntuación o espacios en blanco
        """
        if token.i == token.head.i:                 # Verbo raíz de la oración
            slice = doc[token.i : token.i]        
        elif token.i < token.head.i:                # token a la izquierda de su gobernante
            slice = doc[token.i : token.head.i]  
        else:                                       # token a la derecha de su gobernante
            slice = doc[token.head.i : token.i]  
        return len([x for x in slice if condition_clean(x)]) # condición de para evitar contabilizar signos de puntuación y espacios en blanco