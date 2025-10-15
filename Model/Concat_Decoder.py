import torch
from transformers import BartTokenizer, BartConfig, BartForConditionalGeneration, BartModel,BertPreTrainedModel, BertModel,BertConfig
from transformers.models.bart.modeling_bart import BartDecoder, BartDecoderLayer
from transformers.modeling_outputs import ModelOutput
from dataclasses import dataclass
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.transform_dim = 64
        self.Bert_dim = 768
        self.BART_dim = 1024
        self.summarized_dim = 128


        self.config = BartConfig.from_pretrained('')
        self.model = BartForConditionalGeneration.from_pretrained('')
        self.final_activation_func = nn.GELU()
        self.generation_head = nn.Sequential(nn.Linear(self.transform_dim, self.BART_dim),
                                             self.final_activation_func)
        self.criterion = nn.CrossEntropyLoss()
        self.tokenizer = BartTokenizer.from_pretrained('')

        self.summary_mlp = nn.Sequential(
            nn.Linear(self.BART_dim, 512),
        )
        self.fusion_layer = nn.Sequential(nn.Linear(self.transform_dim + self.summarized_dim, self.BART_dim),
                                             self.final_activation_func)
        self.initial_summarized_embedding = nn.Parameter(torch.randn(self.BART_dim))


    def forward_training(self, x, labels):
        prediction = self.generation_head(x)

        decoder_input_ids = shift_tokens_right(
            labels, self.config.pad_token_id, self.config.decoder_start_token_id
        )

        outputs = self.model(
            inputs_embeds=prediction,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            return_dict=True,
        )

        lm_logits = outputs.logits
        masked_lm_loss = outputs.loss

        probs = lm_logits.softmax(dim=-1)
        values, predictions = probs.topk(1, dim=-1)
        output_ids = torch.squeeze(predictions, dim=-1)

        return {
            'generation': masked_lm_loss,
            'output_ids': output_ids
        }



    def forward_testing(self, x, labels):
        prediction = self.generation_head(x)

        output_ids = self.model.generate(
            inputs_embeds=prediction,
            max_length=labels.size(1),
            num_beams=5,
            do_sample=True,
            repetition_penalty=5.0,
            no_repeat_ngram_size=2,
            early_stopping=True,
        )

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(output_ids, labels.view(-1))

        return {
            'generation': loss,
            'output_ids': output_ids
        }



    def generate_summarized_embedding(self, output_ids):
        output_ids = output_ids.masked_fill(output_ids == self.tokenizer.pad_token_id, 0)

        texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        tokenized = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.model.device)

        with torch.no_grad():
            encoder_outputs = self.model.model.encoder(**tokenized)
            summarized_embedding = encoder_outputs.last_hidden_state.mean(dim=1)  # 或用其他策略
        return summarized_embedding


    def forward_train_generation(self, fmri_embedding, labels, sep_labels, train_tr_step):
        tr_step = train_tr_step
        batch_size, total_tr, embed_dim = fmri_embedding.shape
        all_generated_ids = [[] for _ in range(batch_size)]
        summarized_embedding = self.initial_summarized_embedding.unsqueeze(0).expand(batch_size, -1)
        total_loss = 0.0
        idx = 0
        for start in range(0, total_tr, tr_step):
            end = min(start + tr_step, total_tr)
            current_fmri_embedding = fmri_embedding[:, start:end, :]

            if start != 0:
                expanded_summarized_embedding = summarized_embedding.unsqueeze(1).expand(-1, current_fmri_embedding.size(1), -1)
                expanded_summarized_embedding = self.summary_mlp(expanded_summarized_embedding)
                combined_embedding = torch.cat([current_fmri_embedding, expanded_summarized_embedding], dim=-1)
                fused_embedding = self.fusion_layer(combined_embedding)
            else:
                current_fmri_embedding = self.generation_head(current_fmri_embedding)
                fused_embedding = current_fmri_embedding

            current_labels = np.array(sep_labels[idx])
            if isinstance(current_labels, torch.Tensor):
                current_labels = current_labels.to(device=fmri_embedding.device).clone().detach()
            else:
                current_labels = torch.tensor(current_labels).to(device=fmri_embedding.device).clone().detach()
            decoder_input_ids = shift_tokens_right(
                current_labels, self.config.pad_token_id, self.config.decoder_start_token_id
            )

            outputs = self.model(
                inputs_embeds=fused_embedding,
                labels=current_labels,
                decoder_input_ids=decoder_input_ids,
                return_dict=True,
            )

            lm_logits = outputs.logits
            masked_lm_loss = outputs.loss
            total_loss += masked_lm_loss
            probs = lm_logits.softmax(dim=-1)
            values, predictions = probs.topk(1, dim=-1)
            output_ids = torch.squeeze(predictions, dim=-1)

            for i, ids in enumerate(output_ids):
                all_generated_ids[i].append(ids)

            summarized_embedding = self.generate_summarized_embedding(output_ids)
            idx = idx + 1

        final_generated_ids = [torch.cat(ids, dim=0) for ids in all_generated_ids]

        return {
            'generation': total_loss,
            'output_ids': final_generated_ids
        }



    def forward_test_generation(self, fmri_embedding, labels,sep_labels, train_tr_step):

        tr_step = train_tr_step
        num_beams =

        batch_size, total_tr, embed_dim = fmri_embedding.shape
        all_generated_ids = [[] for _ in range(batch_size)]
        summarized_embedding = self.initial_summarized_embedding.unsqueeze(0).expand(batch_size, -1)
        total_loss = 0.0

        idx = 0

        for start in range(0, total_tr, tr_step):
            end = min(start + tr_step, total_tr)
            current_fmri_embedding = fmri_embedding[:, start:end, :]

            if start != 0:
                expanded_summarized_embedding = summarized_embedding.unsqueeze(1).expand(-1, current_fmri_embedding.size(1), -1)
                expanded_summarized_embedding = self.summary_mlp(expanded_summarized_embedding)
                combined_embedding = torch.cat([current_fmri_embedding, expanded_summarized_embedding], dim=-1)
                fused_embedding = self.fusion_layer(combined_embedding)
            else:
                current_fmri_embedding = self.generation_head(current_fmri_embedding)
                fused_embedding = current_fmri_embedding

            current_labels = np.array(sep_labels[idx])
            if isinstance(current_labels, torch.Tensor):
                current_labels = current_labels.to(device=fmri_embedding.device).clone().detach()
            else:
                current_labels = torch.tensor(current_labels).to(device=fmri_embedding.device).clone().detach()
            # decoder_input_ids = shift_tokens_right(
            #     current_labels, self.config.pad_token_id, self.config.decoder_start_token_id
            # )


            # outputs = self.model(
            #     inputs_embeds=fused_embedding,
            #     decoder_input_ids=decoder_input_ids,
            #     labels=current_labels,
            #     return_dict=True,
            # )
            # loss = outputs.loss

            generated_ids = self.model.generate(
                inputs_embeds=fused_embedding,
                max_length=current_labels.size(1),
                num_beams=num_beams,
                early_stopping=True,
                repetition_penalty=6.5,
                do_sample=True,
            )

            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(generated_ids, labels.view(-1))

            total_loss += loss


            for i, ids in enumerate(generated_ids):
                all_generated_ids[i].append(ids)

            summarized_embedding = self.generate_summarized_embedding(generated_ids)
            idx = idx + 1

        final_generated_ids = [torch.cat(ids, dim=0) for ids in all_generated_ids]

        return {
             #'generation': total_loss,
            'output_ids': final_generated_ids
        }

    def forward_train(self, fmri_embedding, labels, sep_labels, ratio,train_tr_step, global_step=None, total_train_steps=None):
        tr_step = train_tr_step
        batch_size, total_tr, embed_dim = fmri_embedding.shape
        all_generated_ids = [[] for _ in range(batch_size)]
        summarized_embedding = self.initial_summarized_embedding.unsqueeze(0).expand(batch_size, -1)
        total_loss = 0.0
        idx = 0

        if global_step is not None and total_train_steps is not None:
            self.sampling_prob = min(1.0, global_step / (
                        total_train_steps * ratio)) if global_step < total_train_steps * ratio else 1.0
        else:
            self.sampling_prob = 0.0

        for start in range(0, total_tr, tr_step):
            end = min(start + tr_step, total_tr)
            current_fmri_embedding = fmri_embedding[:, start:end, :]

            if start != 0:
                expanded_summarized_embedding = summarized_embedding.unsqueeze(1).expand(-1,current_fmri_embedding.size(1),-1)
                expanded_summarized_embedding = self.summary_mlp(expanded_summarized_embedding)
                combined_embedding = torch.cat([current_fmri_embedding, expanded_summarized_embedding], dim=-1)
                fused_embedding = self.fusion_layer(combined_embedding)
            else:
                current_fmri_embedding = self.generation_head(current_fmri_embedding)
                fused_embedding = current_fmri_embedding

            current_labels = sep_labels[idx]
            if isinstance(current_labels, torch.Tensor):
                current_labels = current_labels.to(device=fmri_embedding.device).clone().detach()
            else:
                current_labels = torch.tensor(current_labels, device=fmri_embedding.device).clone().detach()

            decoder_input_ids_teacher = shift_tokens_right(
                current_labels, self.config.pad_token_id, self.config.decoder_start_token_id
            )

            if self.sampling_prob > 0:
                with torch.no_grad():
                    dummy_outputs = self.model(
                        inputs_embeds=fused_embedding,
                        decoder_input_ids=decoder_input_ids_teacher,
                        return_dict=True
                    )
                    dummy_logits = dummy_outputs.logits
                    dummy_preds = torch.argmax(dummy_logits, dim=-1)

                sample_mask = torch.rand(decoder_input_ids_teacher.shape,
                                         device=fmri_embedding.device) < self.sampling_prob
                sample_mask[:, 0] = False

                decoder_input_ids = torch.where(sample_mask, dummy_preds, decoder_input_ids_teacher)
            else:
                decoder_input_ids = decoder_input_ids_teacher

            outputs = self.model(
                inputs_embeds=fused_embedding,
                labels=current_labels,
                decoder_input_ids=decoder_input_ids,
                return_dict=True,
                output_attentions=True,
            )

            lm_loss = outputs.loss
            total_loss += lm_loss

            probs = outputs.logits.softmax(dim=-1)
            _, predictions = probs.topk(1, dim=-1)
            output_ids = torch.squeeze(predictions, dim=-1)

            for i, ids in enumerate(output_ids):
                all_generated_ids[i].append(ids)

            summarized_embedding = self.generate_summarized_embedding(output_ids)
            idx += 1

        final_generated_ids = [torch.cat(ids, dim=0) for ids in all_generated_ids]

        return {'generation': total_loss, 'output_ids': final_generated_ids}



def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int):
    shifted_input_ids = input_ids.new_zeros(input_ids.shape)
    shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
    shifted_input_ids[:, 0] = decoder_start_token_id

    shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)

    return shifted_input_ids