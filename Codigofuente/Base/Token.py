import spacy


"""
    Es el objeto más básico de todo el texto
"""
class Token():
    """
        Atributos de clase fijos para acelerar el proceso
    """
    __slots__ = (
        'i', 'is_stop', 'is_punct', 'is_space', 'is_sent_start',
        'lemma_', 'pos_', 'tag_', 'dep_', 'text', 'head', 'dd'
    )

    def __init__(self, token_spacy: spacy.tokens.Token) -> None:
        """
        Recibe el objeto Token que se obtuvo usando spaCy y copia los atributos de interés

        Args:
            token_spacy (spacy.token.Token): token de spacy con diferentes atributos. Más info: https://spacy.io/api/token

        Attributes:
            i (int): Identificador único de dentro del documento.
            is_stop (bool): True si es stopword, False en otro caso (eoc).
            is_punct (bool): True si es un signo de puntuación, False eoc.
            is_space (bool): True si es un espacio en blanco, False eoc.
            is_sent_start (bool): True si es el inicio de una oración.
            lemma_ (str): Lema del token.
            pos_ (str): Etiqueta de categoría gramatical universal (POS).
            tag_ (str): Etiqueta de categoría gramatical granulada (TAG).
            dep_ (str): Etiqueta de dependencia gramatical universal (dep).
            text (str): Cadena de texto del token.
            head (str): Gobernante del token en la oración.
            dd (int): Distancia de dependencia inicializada en 0.
        """
        self.i = token_spacy.i                          
        self.is_stop = token_spacy.is_stop              
        self.is_punct = token_spacy.is_punct            
        self.is_space = token_spacy.is_space            
        self.is_sent_start = token_spacy.is_sent_start  
        self.lemma_ = token_spacy.lemma_                
        self.pos_ = token_spacy.pos_                  
        self.tag_ = token_spacy.tag_                    
        self.dep_ = token_spacy.dep_                    
        self.text = token_spacy.text                    
        self.head = token_spacy.head                  
        self.dd = 0                                    


    def __repr__(self) -> str:
        """
        Representa Token como una cadena de texto

        Returns:
            str: Texto del Token.
        """
        return self.text
   
    def __iter__(self):
        """
        Permite iterar sobre cada carácter del token.

        Yields:
            str: Cada uno de los caracteres que componen el texto del token.
        """
        return iter(self.text)
 
    def __len__(self) -> int:
        """
        Devuelve la longitud total del token en caracteres.

        Returns:
            int : Número de caracteres en el texto del token.
        """
        return len(self.text)