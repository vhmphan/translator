import torch
import Translator

device = Translator.device
MAX_LENGTH = Translator.MAX_LENGTH 

hidden_size = 128
batch_size = 32

input_lang, output_lang, train_dataloader = Translator.get_dataloader(batch_size)

encoder = Translator.EncoderRNN(input_lang.n_words, hidden_size).to(device)
decoder = Translator.AttnDecoderRNN(hidden_size, output_lang.n_words).to(device)

Translator.train(train_dataloader, encoder, decoder, 40, print_every=5, plot_every=5)

ckpt = {
    "encoder_state_dict": encoder.state_dict(),
    "decoder_state_dict": decoder.state_dict(),
    "input_lang": input_lang,          # vocab objects (pickleable)
    "output_lang": output_lang,
    "hyperparams": {
        "hidden_size": hidden_size,
        "MAX_LENGTH": MAX_LENGTH,
    },
}

torch.save(ckpt, "seq2seq_%s_%s.pt" % (input_lang.name, output_lang.name))
print("Saved to seq2seq_%s_%s.pt" % (input_lang.name, output_lang.name))