

class Config():

    def __init__(self):

        self.node_sz = 1284

        self.sf_embed_dim = 128
        self.sf_num_heads = 2
        self.sf_num_layers = 8

        self.tf_embed_dim = 64
        self.tf_num_heads = 2
        self.tf_num_layers = 8

        self.decoder_embed_dim = 64
        self.decoder_num_heads = 2
        self.decoder_num_layers = 4


        self.max_num_pos = 1024