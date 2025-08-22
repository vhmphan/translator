import torch
import Translator

device = Translator.device
EOS_token = Translator.EOS_token

# ---- LOAD CHECKPOINT ----
ckpt = torch.load("seq2seq_deu_eng.pt", map_location=device, weights_only=False)

input_lang  = ckpt["input_lang"]
output_lang = ckpt["output_lang"]
hidden_size = ckpt["hyperparams"]["hidden_size"]
MAX_LENGTH  = ckpt["hyperparams"]["MAX_LENGTH"]  # keep consistent with training

# Recreate models with the same sizes
encoder = Translator.EncoderRNN(input_lang.n_words, hidden_size).to(device)
decoder = Translator.AttnDecoderRNN(hidden_size, output_lang.n_words).to(device)

encoder.load_state_dict(ckpt["encoder_state_dict"])
decoder.load_state_dict(ckpt["decoder_state_dict"])

encoder.eval()
decoder.eval()

@torch.no_grad()
def translate(sentence_de):
    sent = Translator.normalizeString(sentence_de)
    inp  = Translator.tensorFromSentence(input_lang, sent)
    
    enc_outs, enc_hidden = encoder(inp)
    dec_outs, _, _ = decoder(enc_outs, enc_hidden, target_tensor=None)

    pred_ids = dec_outs.argmax(dim=-1)[0].tolist()
    words = []
    for idx in pred_ids:
        if idx == EOS_token:
            break
        words.append(output_lang.index2word.get(idx, "<UNK>"))
    return " ".join(words)

try:
    myinput = input("Geben Sie Ihren Satz ein: ").strip()
except EOFError:
    print("Kein Input eingegeben.")

print(myinput)
print("In English: ")
print(translate(myinput))
