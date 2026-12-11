export default function SpeakerAssignmentHint({ model }) {
  const recommendation = model === 'qwen3-asr-1.7b'
    ? 'Qwen3-ASR: consigliata assegnazione speaker «Per parola».'
    : model === 'large-v3-turbo'
      ? 'Large v3 Turbo: consigliata assegnazione speaker «Per segmento».'
      : model === 'large-v3'
        ? 'Large v3: consigliata assegnazione speaker «Per segmento».'
        : 'Assegnazione speaker consigliata: Qwen3-ASR «Per parola»; Large v3 e Turbo «Per segmento».'

  return <p className="text-xs text-gray-400 mt-2" role="note">
    {recommendation} Nei test AMI in inglese, Qwen migliora per parola; large-v3 e Turbo peggiorano rispetto al segmento. Indicazione sperimentale.
  </p>
}
