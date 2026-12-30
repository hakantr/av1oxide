//! Çözücü API'si ve durum makinesi (BLK-01).
//!
//! ## Açık sözleşme (dav1d genel API'si, `src/lib.c`, tek iş parçacığı)
//!
//! | Çağrı | Anlamı | dav1d |
//! |---|---|---|
//! | `Decoder::new(config)` | Yapılandırmayı doğrular, CPU bayraklarını **bir kez** tespit eder ve DSP tablosunu **bir kez** kurar (DSP-01/3-4) | `dav1d_open` + `dav1d_default_settings` |
//! | `send_packet(&Packet)` | OBU'ları sırayla işler; tamamlanan kareyi hemen çözer; hatada paketin kalanı atılır, önceki OBU'ların etkisi kalır | `dav1d_send_data` (`gen_picture`) |
//! | `receive_frame()` | Sıradaki çıktı karesi (`Ok(None)` = şu an yok); varsayılan yalnız gösterilen kareler ve `show_existing` | `dav1d_get_picture` (`EAGAIN` ↔ `Ok(None)`) |
//! | `reset()` | Bekleyen girdi/çıktı, referans yuvaları (başlık + piksel + CDF + segment haritası), dizi ve kare başlığı silinir; yapılandırma korunur | `dav1d_flush` (`src/lib.c:526-557`) |
//! | `flush()` | Girdinin sonu: yeni paket kabul edilmez ([`DecoderState::Draining`]); kalan çıktılar `receive_frame` ile alınır | son `dav1d_send_data`'dan sonra `dav1d_get_picture` ile boşaltma |
//! | `drain_frame_headers()` | Ayrıştırılan kare başlıklarını **çıktı sırasıyla** verir (differential/kabul aracı) | — |
//! | `drop` | `close` eşdeğeridir | `dav1d_close` |
//!
//! Yaşam döngüsü eşdeğerliği `scripts/oracle/lifecycle_oracle.c` (dav1d genel
//! API'si, ayrı süreç) ile `av1oxide-harness lifecycle` karşılaştırılarak
//! sınanır (S2d.2: ard arda akışlar + `reset`, akış ortasında `reset`, OBU
//! bölme, bozuk paket, gönder/al sırası).
//!
//! ## OBU işleme ve hatalar (dav1d `dav1d_parse_obus`, `src/obu.c:1169-1694`)
//!
//! 1. Paket sırayla OBU'lara bölünür ([`crate::bitstream::split_next_with`]);
//!    `obu_has_size_field = 0` olan OBU paketin kalanını kaplar;
//!    `obu_forbidden_bit` yalnız `strict_std_compliance` iken hatadır.
//! 2. Sequence header tam ayrıştırılır; ilk dizi başlığı bekleyen kareyi,
//!    **farklı** dizi başlığı ayrıca referans yuvalarını temizler
//!    (`src/obu.c:1234-1252`). Operating point süzgeci dav1d gibidir.
//! 3. Frame header / frame / tile group OBU'ları dav1d semantiğiyle işlenir;
//!    kare bütün tile'ları gelince **hemen** çözülür. Erken hata (eksik ya da
//!    uyumsuz referans) yuvaları değiştirmez; geç hata (tile boyutu, tile
//!    çözme) yenilenen yuvaları boşaltır (`src/decode.c:3452-3716`).
//! 4. `show_existing_frame` OBU sonunda uygulanır; başarısız olursa başlık
//!    bekler ve sonraki her OBU yeniden dener (`src/obu.c:1527-1548`).
//! 5. Metadata OBU'su dav1d gibi denetlenir (tür leb128'i, HDR CLL/MDCV
//!    taşması); diğer OBU'lar sınırlarıyla atlanır.
//!
//! Bozuk paket [`Error::Bitstream`] (ya da çözme hatası) döner; panik yoktur
//! (GUV-01). Hatadan **önceki** OBU'ların durum değişiklikleri ve çıktıları
//! kalır, paketin kalanı atılır (`src/lib.c:416-431`).

#![forbid(unsafe_code)]

use crate::api::{Config, DecodeFrameType, InloopFilters, Packet};
use crate::bitstream::frame_header::{
    FrameHeader, FrameHeaderContext, FrameType, TileGroupInfo, parse_tile_group,
};
use crate::bitstream::{
    BitReader, Obu, ObuType, SequenceHeader, SequenceHeaderParseOptions, split_next_with,
};
use crate::cpu::CpuFlags;
use crate::decode::intra::{RefFrame, ToolCounts, decode_frame, validate_frame_refs};
use crate::decode::refs::{HeaderReferenceState, RefSlots};
use crate::dsp::DspDispatch;
use crate::error::{BitstreamError, BitstreamErrorKind, Error, Result};
use crate::frame::butce::{Butce, ButceTutucu};
use crate::frame::{BitDepth, ChromaFormat, Frame};
use crate::sync::{Condvar, Mutex};
use crate::thread::{FrameSlot, WorkerPool};
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// Çözücünün çağrı sırası durumu (BLK-01).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecoderState {
    /// Yeni paket kabul edilir.
    Ready,
    /// `flush()` çağrıldı (girdinin sonu): kalan çıktılar `receive_frame` ile
    /// alınır, yeni paket kabul edilmez.
    ///
    /// Bu durumdan [`DecoderState::Ready`]'ye dönüş **yalnız**
    /// [`Decoder::reset`] iledir (dav1d `dav1d_flush` karşılığı). dav1d'de ayrı
    /// bir boşaltma durumu yoktur; tek iş parçacığında çıktılar zaten paket
    /// sırasında hazırdır (`src/lib.c:458-482`).
    Draining,
}

/// HDR Mastering Display Color Volume metaverisi (`OBU_META_HDR_MDCV`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MasteringDisplayMeta {
    pub primaries: [[u16; 2]; 3],
    pub white_point: [u16; 2],
    pub max_luminance: u32,
    pub min_luminance: u32,
}

/// ITU-T T.35 metaverisi (`OBU_META_ITUT_T35`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ItutT35Meta {
    pub country_code: u8,
    pub country_code_extension_byte: u8,
    pub payload: Vec<u8>,
}

/// C-ABI (`Dav1dPicture`) çıktı karesi için eşlik eden başlık, metaveri ve olay bayrakları.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
#[derive(Clone, Debug, Default)]
pub(crate) struct OutputCapiMeta {
    pub seq_hdr: Option<Arc<SequenceHeader>>,
    pub frame_hdr: Option<Arc<FrameHeader>>,
    pub content_light: Option<(u16, u16)>,
    pub mastering_display: Option<MasteringDisplayMeta>,
    pub itut_t35: Vec<ItutT35Meta>,
    pub event_flags: u32,
    pub packet_tag: u64,
    /// Bu çıktı karesinden önce en az bir `OBU_TEMPORAL_DELIMITER` görüldü mü?
    pub new_temporal_unit: bool,
    /// Özel `Dav1dPicAllocator` ile kare gönderim aşamasında ön-tahsis edilmiş resim kimliği (`0` = yok).
    pub prealloc_id: u64,
    /// Bu çıktı karesi `show_existing_frame` yoluyla mı üretildi?
    pub is_show_existing: bool,
    /// Kare hattı (n_fc > 1) gönderim sırası (`InFlightDecodeTask::task_id`); `0` = yok.
    /// Bütçe tabanı yalnız devredilmiş (sıra <= devir sınırı) çıktıları sayar.
    pub sira: u64,
}

/// Özel `Dav1dPicAllocator` için kare gönderim aşamasında (`dav1d_submit_frame` eşleniği)
/// ön-tahsis isteği.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) struct PreallocRequest<'a> {
    pub width: usize,
    pub height: usize,
    pub chroma: ChromaFormat,
    pub bit_depth: BitDepth,
    pub seq_hdr: Option<&'a SequenceHeader>,
    pub frame_hdr: &'a FrameHeader,
    pub content_light: Option<(u16, u16)>,
    pub mastering_display: Option<MasteringDisplayMeta>,
    pub itut_t35: &'a [ItutT35Meta],
    /// İlk karo grubunun (`tile[0].data.m`) C-ABI paket etiketi.
    pub packet_tag: u64,
    /// Verilen ön-tahsis kimliğinin (`prealloc_id`) çözücü içinde halen canlı referansı olup olmadığını döndürür.
    pub is_prealloc_id_alive: &'a dyn Fn(u64) -> bool,
}

/// İlk karo grubundan (`tile[0].data.m`) yakalanan kare paket etiketi ve zaman damgası.
#[derive(Clone, Copy, Debug, Default)]
struct FramePacketInfo {
    tag: u64,
    timestamp: Option<i64>,
}

/// Çözücünün kendi kurduğu hazır yuva vaadinin (`FrameSlot::ready`) referans özeti: bütçe tabanı
/// sayımı (`kalici_bayt`) bu vaatleri kilit almadan sayar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HazirOzet {
    /// `Arc::as_ptr` adresi (tekilleştirme kimliği).
    adres: usize,
    /// [`RefFrame::bayt`] (değişmez: `RefFrame` paylaşıldıktan sonra değiştirilmez).
    bayt: usize,
    /// [`RefFrame::origin_task_id`].
    kaynak: u64,
}

impl HazirOzet {
    fn of(rf: &Arc<RefFrame>) -> Self {
        Self {
            adres: Arc::as_ptr(rf).addr(),
            bayt: rf.bayt(),
            kaynak: rf.origin_task_id,
        }
    }
}

/// Referans yuvası vaatleri. Okuma dizi üzerinden ([`Deref`]); her yazım [`Vaatler::yaz`] ya da
/// [`Vaatler::yaz_hazir`] ile yapılır ve özet dizisini birlikte günceller.
///
/// `yaz_hazir` vaadi bu yapı içinde kurar ve yalnız burada tutar: durumu `Ready`'dir ve öyle kalır
/// (`publish_ready` / `mark_failed` yalnız `Pending` / `Early` durumunu değiştirir; `clear_ready`
/// yalnız uçuştaki görevin kendi `out_slot`'una uygulanır). Bu yüzden özet, yuva aynı vaadi tuttuğu
/// sürece kilitli okumayla aynıdır (hata ayıklama derlemesinde her sayımda denetlenir). Kare hattı
/// dışında (`n_fc = 1`) gösterilen anahtar kare için kurulan yedi vaat, her bütçe sayımında yedi kilit
/// alıp bırakıyordu.
struct Vaatler {
    yuva: [Option<Arc<FrameSlot>>; 8],
    ozet: [Option<HazirOzet>; 8],
}

impl core::ops::Deref for Vaatler {
    type Target = [Option<Arc<FrameSlot>>; 8];

    fn deref(&self) -> &Self::Target {
        &self.yuva
    }
}

impl Vaatler {
    const fn bos() -> Self {
        Self {
            yuva: [None, None, None, None, None, None, None, None],
            ozet: [None; 8],
        }
    }

    /// `i` yuvasına dışarıdan gelen (durumu değişebilen) vaadi yazar; özet silinir.
    fn yaz(&mut self, i: usize, vaat: Option<Arc<FrameSlot>>) {
        self.yuva[i] = vaat;
        self.ozet[i] = None;
    }

    /// `i` yuvasına `rf` için yeni hazır vaat kurar ve özetini kaydeder.
    fn yaz_hazir(&mut self, i: usize, rf: Arc<RefFrame>) {
        self.ozet[i] = Some(HazirOzet::of(&rf));
        self.yuva[i] = Some(FrameSlot::ready(rf));
    }

    /// `i` yuvasının kilitsiz özeti (yalnız [`Vaatler::yaz_hazir`] ile kurulan vaatler için).
    fn ozet(&self, i: usize) -> Option<HazirOzet> {
        self.ozet[i]
    }
}

/// C-ABI katmanından enjekte edilen özel resim ön-tahsis geri çağrısı.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) type PreallocCb<'a> = dyn FnMut(&PreallocRequest<'_>) -> Result<u64> + 'a;

/// Paketler arasında taşınan ayrıştırma durumu (dav1d `Dav1dContext` başlık
/// alanları; OBU başına güncellenir).
#[derive(Clone, Debug, Default)]
struct ParseState {
    /// Etkin sequence header (son başarıyla ayrıştırılan).
    sequence_header: Option<SequenceHeader>,
    /// Etkin sequence header'ın paylaşılan referansı (C-ABI `seq_hdr_ref` için).
    sequence_header_arc: Option<Arc<SequenceHeader>>,
    /// Sonraki çıktı karesine aktarılacak olay bayrakları (`1 = NEW_SEQUENCE`, `2 = NEW_OP_PARAMS_INFO`).
    pending_event_flags: u32,
    /// Etkin HDR Content Light Level metaverisi.
    content_light: Option<(u16, u16)>,
    /// Etkin HDR Mastering Display metaverisi.
    mastering_display: Option<MasteringDisplayMeta>,
    /// Bir sonraki kareye iliştirilecek ITU-T T.35 metaverileri.
    itut_t35: Vec<ItutT35Meta>,
    /// Şu an işlenen paketin C-ABI kimlik etiketi.
    current_packet_tag: u64,
    /// Şu an işlenen paketin zaman damgası.
    current_packet_timestamp: Option<i64>,
    /// Bekleyen karenin ilk karo grubunu (`start == 0`) taşıyan paketin C-ABI etiketi (`dav1d` `tile[0].data.m`).
    first_tile_packet_tag: u64,
    /// Bekleyen karenin ilk karo grubunu (`start == 0`) taşıyan paketin zaman damgası.
    first_tile_packet_timestamp: Option<i64>,
    /// Seçili operating point'in `operating_point_idc` maskesi.
    operating_point_idc: u16,
    /// Seçili operating point'in en büyük spatial katman kimliği.
    max_spatial_id: u8,
    /// Başarıyla uygulanan sequence header sayısı.
    sequence_header_updates: u64,
    /// Operating point katman süzgeciyle atlanan OBU sayısı.
    layer_obus_skipped: u64,
    /// Başlık düzeyi referans durumu (8 yuva + bekleyen kare).
    header_state: HeaderReferenceState,
    /// Tamamlanan karenin geri alma görüntüsü (yenilenen yuvaların eski başlıkları,
    /// [`HeaderReferenceState::complete_frame_geri_al`]); erken hatada `refresh_frame_flags`
    /// maskesiyle geri yüklenir. Kalıcıdır: kare başına sıfırlanıp taşınmaz.
    geri_al: RefSlots,
    /// Ayrıştırılan frame header sayısı (redundant dâhil).
    frame_header_parses: u64,
    /// Tamamlanan (bütün tile'ları gelen) kare sayısı.
    frames_completed: u64,
    /// İşlenen tile group OBU sayısı.
    tile_groups_processed: u64,
    /// Sınırlarıyla atlanan tile verisi (bayt).
    tile_bytes_skipped: u64,
    /// Son işlenen tile group'un başlangıç/bitiş ve boyut bilgisi.
    last_tile_group: Option<TileGroupInfo>,
    /// Bekleyen karenin tile group'ları (dav1d `c->tile[]`): tile boyutları
    /// dav1d gibi **çözme** aşamasında ayrıştırılır (`src/decode.c:3159-3189`).
    pending_groups: Vec<TileGroupRaw>,
    /// Başarısız `show_existing_frame` başlığının yuvası: dav1d bu başlığı
    /// `c->frame_hdr`'de tutar ve sonraki **her** OBU'nun sonunda gösterimi
    /// yeniden dener (`src/obu.c:1527-1548`); yeni frame header ya da yeni
    /// dizi gelene kadar her OBU hata verir.
    dangling_show_existing: Option<usize>,
    /// Bir sonraki çıktı üreten kareye taşınacak zamansal birim sınırı bayrağı
    /// (`OBU_TEMPORAL_DELIMITER` veya yeni dizi başlığı).
    pending_new_temporal_unit: bool,
    /// Son `frame_size_limit` aşımında yakalanan `(width, height, limit)` üçlüsü (C-ABI `ERANGE` günlüğü için).
    last_frame_size_limit_exceeded: Option<(i32, i32, u64)>,
    /// C-ABI (`Dav1dLogger`) için biriken ölümcül olmayan OBU uyarı iletileri (`src/obu.c:1471, 1533, 1547`).
    capi_warnings: Vec<String>,
}

/// Tile group OBU'sunun ham verisi (`tile_start`..=`tile_end`, başlık sonrası).
#[derive(Clone, Debug, Default)]
struct TileGroupRaw {
    start: u16,
    end: u16,
    data: Vec<u8>,
}

/// `receive_frame` çıktısı: çözülen kare, tanımlı desteklenmeyen durum veya
/// C-ABI `out_delayed` halka tamponundan sırayla emekliye ayrılan gecikmeli hata.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum OutputEntry {
    /// Çözülmüş kare.
    Frame(Frame),
    /// Bu çıktı karesi kapsam dışı (inter/filtre/…).
    Unsupported(&'static str),
    /// C-ABI sıkı gecikme kipinde (`capi_strict_frame_delay`) uçuşta oluşan ve
    /// yeni paketin kabulünü kesmeden `dav1d_get_picture`'a ertelenen hata.
    DelayedError(Error),
}

/// Kareler arası boru hattında (`F7b`, `n_fc >= 2`) tamamlanan bir karenin sonucu.
struct CompletedFrame {
    ref_frame: Option<Arc<RefFrame>>,
    decoded_tools: ToolCounts,
    output: Option<(Frame, ToolCounts, OutputCapiMeta)>,
    _butce_tutucu: Vec<ButceTutucu>,
}

/// Uçuşta (`in_flight`) çözülen tek bir karenin eşzamanlı görev durumu (`F7b`).
struct InFlightDecodeTask {
    task_id: u64,
    refresh_frame_flags: u8,
    packet_tag: u64,
    prealloc_id: u64,
    collect_tools: bool,
    out_slot: Arc<FrameSlot>,
    input_refs: Mutex<InFlightInputRefs>,
    started: AtomicBool,
    result: Mutex<Option<Result<CompletedFrame>>>,
    done_cv: Condvar,
}

/// Çözülmekte olan referanslar ve bekleyen vaatleri aynı kilitle okunur.
struct InFlightInputRefs {
    slots: [Option<Arc<FrameSlot>>; 8],
    active: [Option<Arc<RefFrame>>; 8],
}

static NEXT_IN_FLIGHT_TASK_ID: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(1);

impl InFlightDecodeTask {
    fn is_done_nonblocking(&self) -> bool {
        self.result.lock().is_some()
    }
}

/// Kare hattı mantıksal devir penceresi kaydı (teslim zamanı ile muhasebe zamanı ayrımı): her
/// gönderim için bir kayıt; kare erken emekliye ayrılsa (çıktı teslim edilse) bile bayt muhasebesi
/// yalnız belirlenimli devir olayında (`n_fc` dolunca gönderimde, bkz. `devir_ilerlet`) değişir.
struct DevirKaydi {
    /// Gönderim sırası (`task_id` ya da `show_existing` sırası).
    sira: u64,
    /// `Decode` kaydı mı (`false` = `show_existing`).
    decode: bool,
    /// Emekliye ayrılınca devralınan bekçiler (referans, çıktı, kalan rezervasyon); devirde bırakılır.
    tutucular: Vec<ButceTutucu>,
    /// Emekliye ayrılan çıktının sayılan baytı (kare + meta); devirde çıktı penceresine girer.
    cikti_bayt: usize,
    /// `show_existing` girdisinin gönderimde bilinen meta baytı (devire kadar sayılır).
    meta_bayt: usize,
    /// Karenin yenilediği yuvalar (`refresh_frame_flags`; `show_existing` KEY: `0xFF`).
    yenilenen: u8,
    /// Yenilenen yuvalara girecek referans kimliği (`Decode`: kendi sırası; `show`: gösterilen).
    yeni_kimlik: u64,
    /// Gönderimde başvurulan girdi referans kimlikleri (tüketici bitene dek sayılır).
    girdiler: Vec<u64>,
    /// Çözme hatayla bitti (devirde yuvalar boşalır).
    basarisiz: bool,
}

/// Gösterim sırasını (`display order`) koruyan uçuş kuyruğu öğesi (`F7b`).
#[allow(clippy::large_enum_variant)]
enum InFlightEntry {
    /// Arka plan işçi havuzunda çözülen kare.
    Decode(Arc<InFlightDecodeTask>),
    /// Önceki uçuş karelerinin arkasına sırayla eklenmiş gecikmeli `show_existing_frame` çıktısı.
    ShowExisting {
        promise: Arc<FrameSlot>,
        output_seq: u64,
        refresh_all_key: bool,
        capi_meta: OutputCapiMeta,
        packet_timestamp: Option<i64>,
        /// Gönderim sırası (devir kaydı kimliği).
        sira: u64,
        /// Gönderimde kök defterde ayrılan çıktı kopyası rezervasyonu (`U_show`).
        rez: Option<ButceTutucu>,
    },
}

impl InFlightEntry {
    fn sira(&self) -> u64 {
        match self {
            Self::Decode(task) => task.task_id,
            Self::ShowExisting { sira, .. } => *sira,
        }
    }

    fn is_done_nonblocking(&self) -> bool {
        match self {
            Self::Decode(task) => task.is_done_nonblocking(),
            Self::ShowExisting { promise, .. } => promise.is_done_nonblocking(),
        }
    }

    const fn is_decode(&self) -> bool {
        matches!(self, Self::Decode(_))
    }
}

/// AV1 çözücüsü.
///
/// Kurulumda CPU bayrakları tespit edilir ve DSP tablosu **bir kez** seçilir;
/// tablo decoder ömrü boyunca **sabittir** (DSP-01/4 — piksel başına tespit
/// yoktur). F2a'da çözücü bit akışını ayrıştırır, sequence/frame header'ları
/// ve başlık düzeyi referans durumunu tutar; kare üretmez.
///
/// `Clone`: bütün çözücü durumunun bağımsız kopyası (ayrıştırma durumu, çıktı
/// kuyruğu, sayaçlar); referans kareler değişmez `Arc` olarak paylaşılır ve
/// klon kendi bağımsız `WorkerPool` havuzunu kurar. Bir kopyaya gönderilen
/// paket diğerini etkilemez. Bozuk girdi koşusu (harness `mutate --target frame`)
/// aynı önek durumundan çatallamak için kullanır.
pub struct Decoder {
    config: Config,
    state: DecoderState,
    cpu_flags: CpuFlags,
    dsp: DspDispatch,
    pool: WorkerPool,
    parse: ParseState,
    /// Çıktı sırasıyla biriken kare başlıkları.
    frame_outputs: Vec<FrameHeader>,
    /// `frame_outputs` ile hizalı: çıktı karesi **gösterilecek** mi?
    ///
    /// Normal karelerde `show_frame` bayrağı başlıkta taşınır; ancak
    /// `show_existing_frame` çıktısının başlığı **gösterilen** karenin
    /// başlığıdır (`show_frame=0` olabilir). dav1d show_existing karesini her
    /// durumda çıktı olarak verir (`obu.c:1551-1560`), bu yüzden gösterim
    /// bilgisi ayrı tutulur; `framehdr` differential'ı başlığı değiştirmez.
    frame_output_flags: Vec<bool>,
    /// Çıktı sırasıyla biriken kareler / desteklenmeyen çıktılar.
    outputs: VecDeque<OutputEntry>,
    /// Kare hattı (n_fc > 1) çıktı payı penceresi: emekliye ayrılan son `2 * n_fc` çıktının
    /// `(emeklilik sırası, bayt)` kayıtları. Bütçe tabanı çıktıları tüketimden bağımsız bu
    /// pencereden sayar (tüketim deftere dokunmaz).
    cikti_log: VecDeque<(u64, usize)>,
    /// Mantıksal devir penceresi (gönderim sırasıyla; bkz. [`DevirKaydi`]).
    devir: VecDeque<DevirKaydi>,
    /// Son devredilen gönderim sırası: bütçe tabanı yalnız `sıra <= devir_siniri` öğeleri sayar.
    devir_siniri: u64,
    /// Mantıksal yuva gölgesi, gönderim durumu: yuvadaki referansın kimliği (`0` = boş). Yalnız
    /// gönderim dizisinin işlevidir (erken emeklilikten, tüketimden ve zamanlamadan bağımsız).
    golge_g: [u64; 8],
    /// Mantıksal yuva gölgesi, devir durumu (devredilen karelerin etkisi uygulanmış).
    golge_d: [u64; 8],
    /// Emekliye ayrılan karelerin referans baytları (kimlik -> bayt; hata veren kare 0).
    ref_bayt: alloc::collections::BTreeMap<u64, usize>,
    /// Emekliye ayrılan çıktı sayısı (`cikti_log` sırası).
    cikti_sayac: u64,
    /// Tanı: bu kodlayıcıda hesaplanan en büyük kare rezervasyonu `U` (bayt).
    kare_u_max: usize,
    /// Tanı: çıktı penceresinin (`cikti_log`) görülen en büyük bayt toplamı.
    cikti_pencere_max: usize,
    /// Bütçe ayarlı kip: mevcut `send_packet` çağrısında kuyruğa eklenen çıktı sayısı (`f_paket`).
    cikti_f_paket: usize,
    /// Bir pakette görülen en çok kare gönderimi (çıktı penceresi uzunluğu için; akışa özgü).
    cikti_f_en_cok: usize,
    /// Bütçe ayarlı kip: dört çıktı kuyruğunun hedef kapasitesi (yalnız artar; sayım bunun işlevidir).
    cikti_kap_max: usize,
    /// `outputs` ile hizalı tanılama metinleri (çerçeve başına).
    output_errors: VecDeque<Option<String>>,
    /// `outputs` ile hizalı araç sayaçları: **çıktı karesinin kendi**
    /// çözülen karesi (`show_existing` için sıfır).
    output_tools: VecDeque<Option<crate::decode::intra::ToolCounts>>,
    /// `outputs` ile hizalı C-ABI metaveri kayıtları.
    output_capi_meta: VecDeque<OutputCapiMeta>,
    /// Son çözme hatasını üreten paketin C-ABI kimlik etiketi.
    last_error_packet_tag: Option<u64>,
    /// Piksel düzeyi referans yuvaları (piksel + CDF + segment + tmvs).
    pixel_refs: [Option<Arc<RefFrame>>; 8],
    /// Kareler arası boru hattı (`n_fc >= 2`) için referans yuvası vaatleri ve çözücünün kendi
    /// kurduğu hazır vaatlerin kilitsiz özeti ([`Vaatler`]).
    slot_promises: Vaatler,
    /// Uçuşta (`in_flight`) bekleyen kareler ve `show_existing` çıktıları (FIFO).
    in_flight: VecDeque<InFlightEntry>,
    /// Kareler arası boru hattında paylaşılan atomik bütçe defteri.
    pipeline_butce: Arc<Butce>,
    /// Varsa üst katmandan (ör. `avif`) enjekte edilen ortak bütçe defteri.
    shared_butce: Option<Arc<Butce>>,
    /// `reset()` ve `drop()` için uçuş iptal bayrağı.
    cancel_flag: Arc<AtomicBool>,
    /// Başarıyla çözülen kare sayısı.
    decoded_frames: u64,
    /// Kapsam dışı olduğu için çözülemeyen kare sayısı.
    unsupported_frames: u64,
    /// Son çözüm hatasının açıklaması (tanılama; API davranışını değiştirmez).
    last_decode_error: Option<String>,
    /// Son çözülen karenin araç kapsamı sayaçları (tanılama).
    last_tools: Option<crate::decode::intra::ToolCounts>,
    /// Son **çıktı** karesinin araç sayaçları (çıktıya bağlı; §5.8).
    last_output_tools: Option<crate::decode::intra::ToolCounts>,
    /// Çözülen **her** karenin araç sayaçları (tanılama). Çıktı kuyruğu
    /// `show_existing` yüzünden kare sayısından farklı olabildiği için
    /// tablo doğrulaması bu listeden yapılır (T42: `warp_local`).
    decoded_tools: Vec<crate::decode::intra::ToolCounts>,
    /// Tanılama geçmişi (`frame_outputs`, `frame_output_flags`, `decoded_tools`)
    /// toplansın mı? Varsayılan `false` (uzun ömürlü akışlarda sabit bellek).
    collect_diagnostics: bool,
    /// Etkin halka içi filtreler (`dav1d` `inloop_filters` uyumlu; varsayılan [`InloopFilters::ALL`]).
    inloop_filters: InloopFilters,
    /// Çözülecek kare türü filtresi (`dav1d` `decode_frame_type` uyumlu; varsayılan [`DecodeFrameType::All`]).
    decode_frame_type: DecodeFrameType,
    /// Tanılama: yalnız ayrıştırma kipi (varsayılan kapalı; bkz.
    /// [`Decoder::set_parse_only`]).
    parse_only: bool,
    /// C-ABI `dav1d` `out_delayed[0..n_fc]` halka tamponu gecikme uyumu: etkinse `n_fc > 1`
    /// kareleri erken emekliye ayrılmaz, tam `n_fc` yuva dolunca veya `block == true` (`drain`)
    /// çağrısında sırayla teslim edilir (`false` = saf Rust düşük gecikmeli kip).
    capi_strict_frame_delay: bool,
    /// C-ABI `Dav1dLogger.callback` etkin mi? (yalnızca `true` iken `capi_warnings` biriktirilir).
    capi_log_enabled: bool,
    /// Çıktı kuyruğuna şimdiye kadar eklenen giriş sayısı (kare ya da
    /// desteklenmeyen); film grain izinin resim sırası (tanılama).
    outputs_pushed: u64,
    /// Bütçe defterlerinin gördüğü en büyük sayılan canlı bayt (P38; bkz.
    /// [`Decoder::allocation_peak`]).
    allocation_peak: usize,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.cancel_and_drain_in_flight();
        crate::decode::zaman::bosalt();
    }
}

impl Clone for Decoder {
    fn clone(&self) -> Self {
        let mut cloned = Self {
            config: self.config,
            state: self.state,
            cpu_flags: self.cpu_flags,
            dsp: self.dsp,
            pool: WorkerPool::new(self.pool.n_threads()),
            parse: self.parse.clone(),
            frame_outputs: self.frame_outputs.clone(),
            frame_output_flags: self.frame_output_flags.clone(),
            outputs: self.outputs.clone(),
            cikti_log: self.cikti_log.clone(),
            devir: VecDeque::new(),
            devir_siniri: self.devir_siniri,
            golge_g: self.golge_g,
            golge_d: self.golge_d,
            ref_bayt: self.ref_bayt.clone(),
            cikti_sayac: self.cikti_sayac,
            cikti_f_paket: 0,
            cikti_f_en_cok: 0,
            cikti_kap_max: self.cikti_kap_max,
            kare_u_max: self.kare_u_max,
            cikti_pencere_max: self.cikti_pencere_max,
            output_errors: self.output_errors.clone(),
            output_tools: self.output_tools.clone(),
            output_capi_meta: self.output_capi_meta.clone(),
            last_error_packet_tag: self.last_error_packet_tag,
            pixel_refs: self.pixel_refs.clone(),
            slot_promises: Vaatler::bos(),
            in_flight: VecDeque::new(),
            pipeline_butce: Arc::new(Butce::yeni(self.config.allocation_limit, 0)),
            shared_butce: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            decoded_frames: self.decoded_frames,
            unsupported_frames: self.unsupported_frames,
            last_decode_error: self.last_decode_error.clone(),
            last_tools: self.last_tools,
            last_output_tools: self.last_output_tools,
            decoded_tools: self.decoded_tools.clone(),
            collect_diagnostics: self.collect_diagnostics,
            inloop_filters: self.inloop_filters,
            decode_frame_type: self.decode_frame_type,
            parse_only: self.parse_only,
            capi_strict_frame_delay: self.capi_strict_frame_delay,
            capi_log_enabled: self.capi_log_enabled,
            outputs_pushed: self.outputs_pushed,
            allocation_peak: self.allocation_peak(),
        };
        cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
        for entry in &self.in_flight {
            match entry {
                InFlightEntry::ShowExisting {
                    promise,
                    output_seq,
                    refresh_all_key,
                    capi_meta,
                    packet_timestamp,
                    ..
                } => {
                    while !promise.is_done_nonblocking() {
                        if let Some(work) = self.pool.try_pop_async_task() {
                            work();
                        } else {
                            break;
                        }
                    }
                    if let Some(entry) = promise.wait(&self.cancel_flag) {
                        if *refresh_all_key {
                            for (slot, reference) in cloned.pixel_refs.iter_mut().enumerate() {
                                if self.slot_promises[slot]
                                    .as_ref()
                                    .is_some_and(|p| Arc::ptr_eq(p, promise))
                                {
                                    *reference = Some(Arc::clone(&entry));
                                }
                            }
                        }
                        let output_meta = || {
                            let mut meta = capi_meta.clone();
                            meta.event_flags = entry.event_flags;
                            meta.seq_hdr = entry.seq_hdr.clone();
                            meta
                        };
                        let meta_t35_bytes = itut_t35_vec_bytes(&capi_meta.itut_t35);
                        let meta_has_hdr = capi_meta.frame_hdr.is_some();
                        cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                        // Klonun vaatleri döngü bittikten sonra kuruluyor. Şu anda
                        // yalnız `pixel_refs` bu kareyi zaten bütçeye almış olabilir.
                        let extra_rf_bytes = if cloned
                            .pixel_refs
                            .iter()
                            .flatten()
                            .any(|r| Arc::ptr_eq(r, &entry))
                        {
                            0
                        } else {
                            entry.bayt()
                        };
                        let out_butce = Butce::alt_defter(&cloned.pipeline_butce);
                        let mut tools = ToolCounts::default();
                        let frame_res = out_butce
                            .ayir(extra_rf_bytes)
                            .and_then(|()| {
                                cloned.reserve_output_slot(&out_butce, meta_has_hdr, meta_t35_bytes)
                            })
                            .and_then(|()| {
                                build_output_frame_from_ref(
                                    cloned.config.apply_grain,
                                    &cloned.dsp,
                                    &cloned.pool,
                                    &entry,
                                    *output_seq,
                                    &mut tools,
                                    &out_butce,
                                )
                            });
                        cloned.allocation_peak =
                            cloned.allocation_peak.max(cloned.pipeline_butce.tepe());
                        match frame_res {
                            Ok(mut frame) => {
                                if packet_timestamp.is_some() {
                                    frame.metadata_mut().timestamp = *packet_timestamp;
                                }
                                let tutucu = out_butce.devret(out_butce.canli());
                                drop(out_butce);
                                cloned.outputs.push_back(OutputEntry::Frame(frame));
                                cloned.output_errors.push_back(None);
                                cloned.output_tools.push_back(Some(tools));
                                cloned.output_capi_meta.push_back(output_meta());
                                cloned.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
                                    cloned.kalici_bayt(),
                                    tutucu.into_iter().collect(),
                                );
                                cloned.allocation_peak =
                                    cloned.allocation_peak.max(cloned.pipeline_butce.tepe());
                            }
                            Err(err) => {
                                drop(out_butce);
                                let err_butce = Butce::alt_defter(&cloned.pipeline_butce);
                                if cloned
                                    .reserve_output_slot(&err_butce, meta_has_hdr, meta_t35_bytes)
                                    .is_ok()
                                {
                                    cloned.outputs.push_back(OutputEntry::DelayedError(err));
                                    cloned.output_errors.push_back(None);
                                    cloned.output_tools.push_back(None);
                                    cloned.output_capi_meta.push_back(output_meta());
                                }
                                drop(err_butce);
                                cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                            }
                        }
                    }
                }
                InFlightEntry::Decode(task) => {
                    while !task.started.load(Ordering::Acquire) && !task.is_done_nonblocking() {
                        if let Some(work) = self.pool.try_pop_async_task() {
                            work();
                        } else {
                            break;
                        }
                    }
                    let mut guard = task.result.lock();
                    while guard.is_none() {
                        guard = task.done_cv.wait(guard);
                    }
                    match guard.as_ref() {
                        Some(Ok(completed)) => {
                            cloned.decoded_frames += 1;
                            cloned.last_tools = Some(completed.decoded_tools);
                            if cloned.collect_diagnostics && task.collect_tools {
                                let diag_butce = Butce::alt_defter(&cloned.pipeline_butce);
                                if cloned
                                    .reserve_diagnostics_decoded_tools(&diag_butce)
                                    .is_ok()
                                {
                                    cloned.decoded_tools.push(completed.decoded_tools);
                                }
                            }
                            if let Some(ref rf) = completed.ref_frame {
                                for (slot, reference) in cloned.pixel_refs.iter_mut().enumerate() {
                                    if task.refresh_frame_flags & (1 << slot) != 0
                                        && self.slot_promises[slot]
                                            .as_ref()
                                            .is_some_and(|p| Arc::ptr_eq(p, &task.out_slot))
                                    {
                                        *reference = Some(Arc::clone(rf));
                                    }
                                }
                            }
                            if let Some((frame, tools, capi_meta)) = &completed.output {
                                let meta_has_hdr = capi_meta.frame_hdr.is_some();
                                let meta_t35_bytes = itut_t35_vec_bytes(&capi_meta.itut_t35);
                                cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                                let out_butce = Butce::alt_defter(&cloned.pipeline_butce);
                                let clone_res = cloned
                                    .reserve_output_slot(&out_butce, meta_has_hdr, meta_t35_bytes)
                                    .and_then(|()| frame.try_clone(&out_butce));
                                cloned.allocation_peak =
                                    cloned.allocation_peak.max(cloned.pipeline_butce.tepe());
                                match clone_res {
                                    Ok(cloned_frame) => {
                                        let tutucu = out_butce.devret(out_butce.canli());
                                        drop(out_butce);
                                        cloned.outputs.push_back(OutputEntry::Frame(cloned_frame));
                                        cloned.output_errors.push_back(None);
                                        cloned.output_tools.push_back(Some(*tools));
                                        cloned.output_capi_meta.push_back(capi_meta.clone());
                                        cloned.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
                                            cloned.kalici_bayt(),
                                            tutucu.into_iter().collect(),
                                        );
                                        cloned.allocation_peak = cloned
                                            .allocation_peak
                                            .max(cloned.pipeline_butce.tepe());
                                    }
                                    Err(err) => {
                                        drop(out_butce);
                                        let err_butce = Butce::alt_defter(&cloned.pipeline_butce);
                                        if cloned
                                            .reserve_output_slot(
                                                &err_butce,
                                                meta_has_hdr,
                                                meta_t35_bytes,
                                            )
                                            .is_ok()
                                        {
                                            cloned
                                                .outputs
                                                .push_back(OutputEntry::DelayedError(err));
                                            cloned.output_errors.push_back(None);
                                            cloned.output_tools.push_back(None);
                                            cloned.output_capi_meta.push_back(capi_meta.clone());
                                        }
                                        drop(err_butce);
                                        cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                                    }
                                }
                            } else {
                                cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                            }
                        }
                        Some(Err(err)) => {
                            for (slot, reference) in cloned.pixel_refs.iter_mut().enumerate() {
                                if task.refresh_frame_flags & (1 << slot) != 0 {
                                    *reference = None;
                                }
                            }
                            cloned.unsupported_frames += 1;
                            let err_butce = Butce::alt_defter(&cloned.pipeline_butce);
                            if cloned.reserve_output_slot(&err_butce, false, 0).is_ok() {
                                cloned
                                    .outputs
                                    .push_back(OutputEntry::DelayedError(err.clone()));
                                cloned.output_errors.push_back(None);
                                cloned.output_tools.push_back(None);
                                cloned.output_capi_meta.push_back(OutputCapiMeta {
                                    packet_tag: task.packet_tag,
                                    prealloc_id: task.prealloc_id,
                                    ..OutputCapiMeta::default()
                                });
                            }
                            drop(err_butce);
                            cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
                        }
                        None => {}
                    }
                }
            }
        }
        if self.config.effective_frame_delay() > 1 {
            for (i, slot_p) in self.slot_promises.iter().enumerate() {
                match slot_p {
                    Some(promise) => {
                        while !promise.is_done_nonblocking() {
                            if let Some(work) = self.pool.try_pop_async_task() {
                                work();
                            } else {
                                break;
                            }
                        }
                        if let Some(rf) = promise.wait(&self.cancel_flag) {
                            cloned.pixel_refs[i] = Some(Arc::clone(&rf));
                            cloned.slot_promises.yaz_hazir(i, rf);
                        } else {
                            cloned.pixel_refs[i] = None;
                            cloned.slot_promises.yaz(i, Some(Arc::clone(promise)));
                        }
                    }
                    None => {
                        cloned.pixel_refs[i] = None;
                        cloned.slot_promises.yaz(i, None);
                    }
                }
            }
        } else {
            for (i, r) in cloned.pixel_refs.iter().enumerate() {
                if let Some(rf) = r {
                    cloned.slot_promises.yaz_hazir(i, Arc::clone(rf));
                }
            }
        }
        cloned.pipeline_butce.taban_guncelle(cloned.kalici_bayt());
        cloned.allocation_peak = cloned
            .allocation_peak
            .max(self.allocation_peak())
            .max(cloned.pipeline_butce.tepe());
        cloned
    }
}

impl Decoder {
    /// Yapılandırmayı doğrulayıp çözücüyü kurar.
    ///
    /// [`Config::validate`] sonrasında kullanıcı maskesi [`CpuFlags::detect`]
    /// çıktısından düşülür ve etkin bayrakların DSP tablosu alınır.
    ///
    /// # Hatalar
    ///
    /// [`Error::InvalidArgument`]: bkz. [`Config::validate`].
    pub fn new(config: Config) -> Result<Self> {
        Self::new_inner(config, None)
    }

    /// Dış katmanla (ör. `avif` kapsayıcı/karo/renk hattı) tek bir atomik `Arc<Butce>`
    /// defterini paylaşan çözücü oluşturur.
    pub(crate) fn new_with_shared_budget(
        mut config: Config,
        shared_butce: Arc<Butce>,
    ) -> Result<Self> {
        config.allocation_limit = shared_butce.sinir();
        Self::new_inner(config, Some(shared_butce))
    }

    fn new_inner(config: Config, shared_butce: Option<Arc<Butce>>) -> Result<Self> {
        config.validate()?;
        let detected = CpuFlags::detect();
        let effective = detected.difference(config.cpu_mask);
        let pool = WorkerPool::new(config.effective_threads());
        let pipeline_butce = match shared_butce {
            Some(ref ust) => Arc::new(Butce::alt_defter(ust)),
            None => Arc::new(Butce::yeni(config.allocation_limit, 0)),
        };
        Ok(Self {
            config,
            state: DecoderState::Ready,
            cpu_flags: effective,
            dsp: DspDispatch::select_for_decoder(effective),
            pool,
            parse: ParseState::default(),
            frame_outputs: Vec::new(),
            frame_output_flags: Vec::new(),
            outputs: VecDeque::new(),
            cikti_log: VecDeque::new(),
            devir: VecDeque::new(),
            devir_siniri: 0,
            golge_g: [0; 8],
            golge_d: [0; 8],
            ref_bayt: alloc::collections::BTreeMap::new(),
            cikti_sayac: 0,
            cikti_f_paket: 0,
            cikti_f_en_cok: 0,
            cikti_kap_max: 0,
            kare_u_max: 0,
            cikti_pencere_max: 0,
            output_errors: VecDeque::new(),
            output_tools: VecDeque::new(),
            output_capi_meta: VecDeque::new(),
            last_error_packet_tag: None,
            pixel_refs: [None, None, None, None, None, None, None, None],
            slot_promises: Vaatler::bos(),
            in_flight: VecDeque::new(),
            pipeline_butce,
            shared_butce,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            decoded_frames: 0,
            unsupported_frames: 0,
            last_decode_error: None,
            last_tools: None,
            last_output_tools: None,
            decoded_tools: Vec::new(),
            collect_diagnostics: false,
            inloop_filters: InloopFilters::ALL,
            decode_frame_type: DecodeFrameType::All,
            parse_only: false,
            capi_strict_frame_delay: false,
            capi_log_enabled: false,
            outputs_pushed: 0,
            allocation_peak: 0,
        })
    }

    /// `origin_task_id`'si `kaynak` olan referansın onu üreten uçuş görevinden emekliye ayrılıp
    /// ayrılmadığını (`kalici_bayt()` sorumluluğunda olup olmadığını) döndürür.
    fn is_task_retired(&self, kaynak: u64) -> bool {
        kaynak == 0
            || !self
                .in_flight
                .iter()
                .any(|e| matches!(e, InFlightEntry::Decode(t) if t.task_id == kaynak))
    }

    /// Bütçe defterinin tabanı (P38, `Config::allocation_limit`): kare dışında
    /// yaşayan sayılan ayırmalar — benzersiz referans kareleri
    /// ([`RefFrame::bayt`]), çıktı kuyruğundaki kareler, bekleyen tile verisi
    /// ve kare başına büyüyen tanılama kuyrukları (başlık ve araç sayaçları).
    fn kalici_bayt(&self) -> usize {
        self.kalici_bayt_with_ref(None)
    }

    /// Kuyruktan alınan `show_existing` girdisinin canlı referansı da aynı
    /// sayımda tekilleştirilir. İşçi, sayım sırasında kendi kopyasını bırakabilir.
    fn kalici_bayt_with_ref(&self, held_ref: Option<&Arc<RefFrame>>) -> usize {
        let mut toplam = 0usize;
        let mut seen_refs: [usize; 64] = [0; 64];
        let mut seen_len = 0usize;
        let pipeline_modu = self.config.effective_frame_delay() > 1;
        let devir_siniri = self.devir_siniri;
        let mut say = |oz: HazirOzet, require_retired: bool| {
            if pipeline_modu {
                // Devir sınırının ötesindeki kareler (erken emekli olsalar da) kare
                // rezervasyonunun (U) içindedir; tabana girmez.
                if oz.kaynak != 0 && oz.kaynak > devir_siniri {
                    return;
                }
            } else if require_retired && !self.is_task_retired(oz.kaynak) {
                return;
            }
            if !seen_refs[..seen_len].contains(&oz.adres) {
                if seen_len < seen_refs.len() {
                    seen_refs[seen_len] = oz.adres;
                    seen_len += 1;
                }
                toplam = toplam.saturating_add(oz.bayt);
            }
        };
        for r in self.pixel_refs.iter().flatten() {
            if !pipeline_modu {
                say(HazirOzet::of(r), false);
            }
        }
        if let Some(r) = held_ref
            && !pipeline_modu
        {
            say(HazirOzet::of(r), true);
        }
        // Vaatlerdeki hazır referanslar yalnız kare hattı dışında sayılır (bu sayım kare başına
        // birkaç kez yapılır). Çözücünün kurduğu hazır vaatler özetten, diğerleri kilit altında
        // `Arc` kopyalanmadan okunur.
        if !pipeline_modu {
            for (i, p) in self.slot_promises.iter().enumerate() {
                let Some(p) = p else { continue };
                if let Some(oz) = self.slot_promises.ozet(i) {
                    debug_assert_eq!(
                        p.ready_ile(HazirOzet::of),
                        Some(oz),
                        "yuva {i}: hazır vaat özeti kilitli okumayla uyuşmuyor"
                    );
                    say(oz, true);
                } else {
                    p.ready_ile(|r| say(HazirOzet::of(r), true));
                }
            }
        }
        for entry in self.in_flight.iter().filter(|_| !pipeline_modu) {
            match entry {
                InFlightEntry::Decode(task) => {
                    let input_refs = task.input_refs.lock();
                    for r in input_refs.active.iter().flatten() {
                        say(HazirOzet::of(r), true);
                    }
                    for p in input_refs.slots.iter().flatten() {
                        p.ready_ile(|r| say(HazirOzet::of(r), true));
                    }
                    drop(input_refs);
                    task.out_slot.ready_ile(|r| say(HazirOzet::of(r), true));
                }
                InFlightEntry::ShowExisting { promise, .. } => {
                    promise.ready_ile(|r| say(HazirOzet::of(r), true));
                }
            }
        }
        let pipeline = self.config.effective_frame_delay() > 1;
        if pipeline {
            // Referanslar gerçek duruma değil mantıksal gölgeye göre sayılır (belirlenimli).
            toplam = toplam.saturating_add(self.golge_ref_bayti());
        }
        // Kare hattında çıktı kuyruğu kapasiteleri (VecDeque büyüme geçmişi tüketim desenine
        // bağlıdır) sabit bir alt sınırla (`4 * n_fc + 4` girdi) birlikte `max` alınır.
        let q_len = if self.config.allocation_limit.is_some() {
            self.cikti_kap_max
                .max((16 * self.config.effective_frame_delay() + 16).next_power_of_two())
        } else {
            (16 * self.config.effective_frame_delay() + 16).next_power_of_two()
        };
        // Kuyruk uzunluğu üst sınırı (bütçe ayarlı kip, geri basınç kuralı): `send_packet` yalnız
        // `outputs.len() < n_fc` iken paket kabul eder; kabul edilen tek pakette en çok `n_fc`
        // uçuştaki kare + pakette gönderilen `F` kare emekliye ayrılabilir. Bekleyen çıktı en çok
        // `(n_fc - 1) + n_fc + F`; `16 * n_fc + 16` bu sınırı `F <= 14 * n_fc + 17` kareye kadar
        // karşılar (bir paketteki kare sayısı için pratik üst sınır). Aşılırsa kapasite büyür ve
        // sayım gerçek kapasiteye döner (geçmişe bağlı); hata ayıklama derlemesi bunu yakalar.
        #[cfg(debug_assertions)]
        if pipeline && self.config.allocation_limit.is_some() {
            debug_assert!(
                self.outputs.len() <= self.outputs.capacity()
                    && self.outputs.capacity() <= q_len
                    && self.output_errors.capacity() <= q_len
                    && self.output_tools.capacity() <= q_len
                    && self.output_capi_meta.capacity() <= q_len,
                "çıktı kuyruğu kapasitesi hedefi aştı: kapasite {} > {q_len}",
                self.outputs.capacity()
            );
        }
        let kap = |gercek: usize, boyut: usize| -> usize {
            let g = gercek.saturating_mul(boyut);
            if pipeline {
                g.max(q_len.saturating_mul(boyut))
            } else {
                g
            }
        };
        toplam = toplam.saturating_add(kap(
            self.outputs.capacity(),
            core::mem::size_of::<OutputEntry>(),
        ));
        let mut cikti_gercek = 0usize;
        for (i, entry) in self.outputs.iter().enumerate() {
            if let OutputEntry::Frame(f) = entry {
                let sira = self.output_capi_meta.get(i).map_or(0, |m| m.sira);
                if pipeline && sira > devir_siniri {
                    continue;
                }
                cikti_gercek = cikti_gercek.saturating_add(f.allocation_bytes());
            }
        }
        // Kare hattında (n_fc > 1) çıktı payı: son `2 * n_fc` emeklilik penceresindeki çıktılar
        // tüketilmiş olsun olmasın sayılır (tüketim deftere dokunmaz); pencereden eski ama hâlâ
        // kuyrukta bekleyenler gerçek sayımla korunur (sınır asla gevşemez).
        let mut meta_gercek = 0usize;
        for meta in &self.output_capi_meta {
            if pipeline && meta.sira > devir_siniri {
                continue;
            }
            meta_gercek = meta_gercek.saturating_add(itut_t35_vec_bytes(&meta.itut_t35));
            if meta.frame_hdr.is_some() {
                meta_gercek = meta_gercek.saturating_add(core::mem::size_of::<FrameHeader>());
            }
        }
        let cikti_gercek = cikti_gercek.saturating_add(if pipeline { meta_gercek } else { 0 });
        let cikti_sayilan = if pipeline {
            let pencere: usize = self.cikti_log.iter().map(|&(_, b)| b).sum();
            cikti_gercek.max(pencere)
        } else {
            cikti_gercek
        };
        toplam = toplam.saturating_add(cikti_sayilan);
        toplam = toplam.saturating_add(kap(
            self.output_errors.capacity(),
            core::mem::size_of::<Option<String>>(),
        ));
        for err_str in self.output_errors.iter().flatten() {
            toplam = toplam.saturating_add(err_str.capacity());
        }
        toplam = toplam.saturating_add(
            self.parse
                .pending_groups
                .capacity()
                .saturating_mul(core::mem::size_of::<TileGroupRaw>()),
        );
        for group in &self.parse.pending_groups {
            toplam = toplam.saturating_add(group.data.capacity());
        }
        toplam = toplam.saturating_add(itut_t35_vec_bytes(&self.parse.itut_t35));
        // Süreç genelindeki DSP kurulum sırası tablosu (ilk SIMD çözücüde ayrılır, süreç boyunca
        // canlı; bütçe sınırı gerçek yığını kapsasın diye kalıcı tabanda sayılır).
        toplam = toplam.saturating_add(crate::dsp::kurulum_sirasi_bayt());
        // `OutputCapiMeta::sira` (kare hattı devir sırası) yalnız `n_fc > 1` içindir; `n_fc = 1`
        // sayımı ve tepesi bu alandan etkilenmemelidir (aynı bayt boyutu sayılır).
        let meta_boyut = if pipeline {
            core::mem::size_of::<OutputCapiMeta>()
        } else {
            core::mem::size_of::<OutputCapiMeta>() - core::mem::size_of::<u64>()
        };
        toplam = toplam.saturating_add(kap(self.output_capi_meta.capacity(), meta_boyut));
        if !pipeline {
            toplam = toplam.saturating_add(meta_gercek);
        }
        if pipeline {
            // Uçuş kuyruğu terimleri gönderim dizisinin işlevidir: sabit pay (`n_fc` girdi) +
            // devre kadar sayılan `show_existing` meta baytları (erken emeklilikten bağımsız).
            let n_fc = self.config.effective_frame_delay();
            toplam = toplam.saturating_add(kap(
                self.in_flight.capacity(),
                core::mem::size_of::<InFlightEntry>(),
            ));
            toplam = toplam.saturating_add(
                (n_fc + 1).saturating_mul(core::mem::size_of::<InFlightDecodeTask>()),
            );
            for k in &self.devir {
                toplam = toplam.saturating_add(k.meta_bayt);
            }
        } else {
            toplam = toplam.saturating_add(
                self.in_flight
                    .capacity()
                    .saturating_mul(core::mem::size_of::<InFlightEntry>()),
            );
            for entry in &self.in_flight {
                match entry {
                    InFlightEntry::Decode(_) => {
                        toplam = toplam.saturating_add(core::mem::size_of::<InFlightDecodeTask>());
                    }
                    InFlightEntry::ShowExisting { capi_meta, .. } => {
                        toplam = toplam.saturating_add(itut_t35_vec_bytes(&capi_meta.itut_t35));
                        if capi_meta.frame_hdr.is_some() {
                            toplam = toplam.saturating_add(core::mem::size_of::<FrameHeader>());
                        }
                    }
                }
            }
        }
        toplam
            .saturating_add(
                self.frame_outputs
                    .capacity()
                    .saturating_mul(core::mem::size_of::<FrameHeader>()),
            )
            .saturating_add(
                self.frame_output_flags
                    .capacity()
                    .saturating_mul(core::mem::size_of::<bool>()),
            )
            .saturating_add(
                self.decoded_tools
                    .capacity()
                    .saturating_mul(core::mem::size_of::<crate::decode::intra::ToolCounts>()),
            )
            .saturating_add(kap(
                self.output_tools.capacity(),
                core::mem::size_of::<Option<crate::decode::intra::ToolCounts>>(),
            ))
    }

    /// Kare hattı (n_fc > 1) karesinin bellek rezervasyonu `U` (bayt): kareyi çözen işçinin kare
    /// içi ayırmalarının (düzlemler, süzgeç ve hareket vektörü yapıları, karo tamponları, döngü
    /// süzgeçleri, çıktı kopyası) başlıktan ve yapılandırmadan hesaplanan, içerikten bağımsız
    /// üst sınırı. Aşım kök deftere taşar ve sayılır ([`crate::kare_butce_asimlari`]).
    fn kare_rezervasyonu(
        &self,
        header: &FrameHeader,
        chroma: ChromaFormat,
        bd: BitDepth,
        sb128: bool,
        tile_bayti: usize,
        want_output: bool,
    ) -> Result<usize> {
        let w = header.width[0].max(header.width[1]).max(1) as usize;
        let h = header.height.max(1) as usize;
        let [y, u, v] = crate::decode::intra::PicBuf::plane_byte_lens(w, h, chroma, bd)?;
        let p = y.saturating_add(u).saturating_add(v);
        let px = w.saturating_mul(h);
        let bpp = bd.bytes_per_sample();
        let n_karo = usize::from(header.tiling.cols) * usize::from(header.tiling.rows);
        let n_scr = self.pool.n_threads().min(n_karo.max(1)).saturating_add(1);
        let scratch = n_scr.saturating_mul(256_000usize.saturating_mul(bpp));
        let cikti = if want_output { p } else { 0 };
        // Döngü süzgeçleri: CDEF/LR kopyaları kare ortası tepeyi belirler (en çok bir tanesi).
        // SB satırı boru hattı (`boru_hatti_coz`) tam bir gölge resim (`g_pic`, `p` bayt) ayırır:
        // 4:4:4'te `2 * y < p` olduğundan terim en az `p`dir.
        let dongu = (y.saturating_mul(2)).max(p);
        // Erken yayın iskeleti (`decode_frame`, `!has_limit`): bütçe sınırı yokken yenilenen
        // kareler ikinci bir tam piksel kümesi (`pix_pic`) ayırır; sınır varken kapalıdır.
        let erken = if header.refresh_frame_flags != 0 && !self.pipeline_butce.has_limit() {
            p
        } else {
            0
        };
        // Çok karolu kare (`decode_tiles_parallel`): en büyük karo dalgasının geçici tamponları ve
        // ham karo verisi kopyaları (tahsisle aynı işlevlerle; `intra::DalgaGirdi`).
        let karo_dalga = match crate::decode::intra::karo_dalgasi_ust_siniri(
            header,
            chroma,
            bd,
            sb128,
            self.pool.n_threads(),
        )? {
            0 => 0,
            dalga => dalga.saturating_add(tile_bayti),
        };
        // İki geçişli karo bantları (sabit boyutlu, içerikten bağımsız; yalnız iki geçişli
        // çözülebilecek karelerde): `decode_frame` bant toplamını kare başında defterden ayırır.
        // Görev grafiği (`AV1OXIDE_M4E`) bu kareyi çözecekse iki geçiş kapalıdır ve rezervasyon
        // başlıktan hesaplanan görev grafiği üst sınırıdır (`decode_frame` ile aynı koşul işlevi).
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let graf = if crate::decode::intra::graf_kosulu(
            header,
            sb128,
            self.pool.n_threads(),
            self.pool.is_parallel(),
            !self.pipeline_butce.has_limit(),
        ) {
            crate::decode::intra::graf_ust_siniri(header, chroma, bd, sb128, self.pool.n_threads())?
        } else {
            0
        };
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let graf = 0usize;
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let bant = if graf != 0 {
            0
        } else {
            crate::decode::intra::kare_bant_ust_siniri(
                header,
                chroma,
                sb128,
                self.pool.n_threads(),
                // `decode_frame` her karede (yenilemeyenlerde de) erken yayın isteği alır: yalnız sınırsız.
                !self.pipeline_butce.has_limit(),
            )
        };
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let bant = 0usize;
        // Görev grafiği (`AV1OXIDE_M4E`) tmvs satır yayını: ikinci tmvs ızgarası.
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let tmvs2 = crate::decode::intra::kare_tmvs_ikinci_kopya_bayti(header);
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let tmvs2 = 0usize;
        // SB satırı boru hattı paketleri (`std`, wasm dışı).
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let sb_paketleri = crate::decode::sbpipe::paket_ust_siniri(128, w, h, p);
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let sb_paketleri = 0usize;
        // Ham karo verisi `grup_bayti` (T.35 yükü ve başlık dahil) kare tutucusunda ayrıca sayılır;
        // burada yalnız karo baytı kopyaları (tek karolu karede de ayrılan işlem tamponu payı).
        Ok(tile_bayti
            .saturating_add(karo_dalga)
            .saturating_add(p)
            .saturating_add(erken)
            .saturating_add(cikti)
            .saturating_add(px / 2)
            .saturating_add(px / 8)
            .saturating_add(px)
            .saturating_add(scratch)
            .saturating_add(dongu)
            .saturating_add(sb_paketleri)
            .saturating_add(bant)
            .saturating_add(graf)
            .saturating_add(tmvs2)
            .saturating_add(64 * 1024))
    }

    /// Mantıksal gölgeye göre sayılan referans baytı: devredilmiş yuva durumu ile henüz
    /// devredilmemiş kayıtların girdi referanslarının (kimliğe göre tekilleştirilmiş) toplamı.
    /// Yalnız devredilmiş (`kimlik <= devir_siniri`) kareler sayılır; ötekiler kare rezervasyonundadır.
    fn golge_ref_bayti(&self) -> usize {
        let mut gorulen: Vec<u64> = Vec::new();
        let mut toplam = 0usize;
        let mut ekle = |kimlik: u64| {
            if kimlik == 0 || kimlik > self.devir_siniri || gorulen.contains(&kimlik) {
                return;
            }
            gorulen.push(kimlik);
            toplam = toplam.saturating_add(self.ref_bayt.get(&kimlik).copied().unwrap_or(0));
        };
        for &k in &self.golge_d {
            ekle(k);
        }
        for kayit in &self.devir {
            for &k in &kayit.girdiler {
                ekle(k);
            }
        }
        toplam
    }

    /// Tanı (test): şimdiye kadar hesaplanan en büyük kare rezervasyonu `U` (bayt); yalnız kare hattı.
    #[doc(hidden)]
    pub fn kare_rezervasyon_en_buyuk(&self) -> usize {
        self.kare_u_max
    }

    /// Tanı (test): çıktı penceresinin görülen en büyük bayt toplamı; yalnız kare hattı.
    #[doc(hidden)]
    pub fn cikti_penceresi_en_buyuk(&self) -> usize {
        self.cikti_pencere_max
    }

    /// Hata ayıklama derlemesinde değişmez: gerçek durumdaki (yuvalar, vaatler, uçuştaki girdiler)
    /// devredilmiş referansların kimliğe göre tekilleştirilmiş baytı, mantıksal gölgenin sayımını
    /// aşamaz (`gercek <= sayilan`). Bütçe gerçek belleği sınırlar.
    ///
    /// Hata veren karenin iskeletini, onu erken almış uçuştaki bağımlı kare bitene dek tutar; böyle bir
    /// kare referans sayılmaz. İskelet yalnız sınırsız kipte yayınlandığından yalnız orada atlanır.
    #[cfg(debug_assertions)]
    fn golge_denetimi(&self) {
        if self.config.effective_frame_delay() <= 1 {
            return;
        }
        let mut gorulen: Vec<*const RefFrame> = Vec::new();
        let mut gercek = 0usize;
        let sinir = self.devir_siniri;
        let sinirsiz = self.config.allocation_limit.is_none();
        let mut say = |r: &Arc<RefFrame>| {
            if r.origin_task_id == 0 || r.origin_task_id > sinir {
                return;
            }
            if sinirsiz && self.ref_bayt.get(&r.origin_task_id) == Some(&0) {
                return;
            }
            let p = Arc::as_ptr(r);
            if !gorulen.contains(&p) {
                gorulen.push(p);
                gercek = gercek.saturating_add(r.bayt());
            }
        };
        for r in self.pixel_refs.iter().flatten() {
            say(r);
        }
        for r in self
            .slot_promises
            .iter()
            .flatten()
            .filter_map(|p| p.peek_ready())
        {
            say(&r);
        }
        for e in &self.in_flight {
            match e {
                InFlightEntry::Decode(t) => {
                    let g = t.input_refs.lock();
                    for r in g.active.iter().flatten() {
                        say(r);
                    }
                    for p in g.slots.iter().flatten() {
                        if let Some(r) = p.peek_ready() {
                            say(&r);
                        }
                    }
                }
                InFlightEntry::ShowExisting { promise, .. } => {
                    if let Some(r) = promise.peek_ready() {
                        say(&r);
                    }
                }
            }
        }
        let sayilan = self.golge_ref_bayti();
        debug_assert!(
            gercek <= sayilan,
            "bütçe gölgesi gerçek referans belleğinin altında: gerçek {gercek} > sayılan {sayilan}"
        );
    }

    /// Emekliye ayrılan kare için devir kaydını doldurur (bekçiler ve çıktı baytı); muhasebe
    /// devir olayına (`devir_ilerlet`) kadar değişmez. Kayıt yoksa (sıfırlama sonrası) bekçiler
    /// hemen bırakılır.
    fn devir_kaydet(&mut self, sira: u64, mut tutucular: Vec<ButceTutucu>, cikti_bayt: usize) {
        if let Some(k) = self.devir.iter_mut().find(|k| k.sira == sira) {
            k.tutucular.append(&mut tutucular);
            k.cikti_bayt = cikti_bayt;
        }
    }

    /// Kare hattı devir olayı: mantıksal pencerede `n_fc` dolu iken en eski kayıtları devreder
    /// (`sayac_hepsi`: pencere doluluğu tüm girdilerle mi yoksa yalnız `Decode` girdileriyle mi
    /// ölçülür). Devredilen karelerin bekçileri ve çıktı payı tek bir net taban güncellemesiyle
    /// uygulanır. Gerçek emeklilik teslim zamanında (erken ya da gönderimde) olur; muhasebe yalnız
    /// buradadır, böylece tepe iş parçacığı zamanlamasından ve erken tesliminden bağımsızdır.
    fn devir_ilerlet(&mut self, sayac_hepsi: bool) -> Result<()> {
        let n_fc = self.config.effective_frame_delay();
        let mut birakilacak: Vec<ButceTutucu> = Vec::new();
        let mut degisti = false;
        loop {
            let dolu = if sayac_hepsi {
                self.devir.len()
            } else {
                self.devir.iter().filter(|k| k.decode).count()
            };
            if dolu < n_fc {
                break;
            }
            let Some(sira) = self.devir.front().map(|k| k.sira) else {
                break;
            };
            while self.in_flight.front().is_some_and(|e| e.sira() <= sira) {
                self.retire_front_in_flight(true)?;
            }
            let Some(mut k) = self.devir.pop_front() else {
                break;
            };
            self.devir_siniri = k.sira;
            for (yuva, d) in self.golge_d.iter_mut().enumerate() {
                if k.yenilenen & (1 << yuva) != 0 {
                    *d = if k.basarisiz { 0 } else { k.yeni_kimlik };
                }
            }
            birakilacak.append(&mut k.tutucular);
            if k.cikti_bayt > 0 {
                self.cikti_kaydet(k.cikti_bayt);
            }
            degisti = true;
        }
        if degisti {
            let sinir = self.devir_siniri;
            let mut kullanilan: Vec<u64> = self
                .golge_d
                .iter()
                .chain(self.golge_g.iter())
                .copied()
                .collect();
            for k in &self.devir {
                kullanilan.extend(k.girdiler.iter().copied());
            }
            self.ref_bayt
                .retain(|kimlik, _| *kimlik > sinir || kullanilan.contains(kimlik));
            self.pipeline_butce
                .taban_guncelle_ve_tutuculari_birak(self.kalici_bayt(), birakilacak);
            self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
        }
        #[cfg(debug_assertions)]
        self.golge_denetimi();
        Ok(())
    }

    /// Emekliye ayrılan bir çıktının `bayt`ını pencereye ekler ve pencere dışına çıkanları atar.
    fn cikti_kaydet(&mut self, bayt: usize) {
        self.cikti_sayac = self.cikti_sayac.wrapping_add(1);
        self.cikti_log.push_back((self.cikti_sayac, bayt));
        self.cikti_pencere_max = self
            .cikti_pencere_max
            .max(self.cikti_log.iter().map(|&(_, b)| b).sum());
        // Kuyrukta (sınır `n_fc`, paket içinde paket başına kare sayısı kadar aşılabilir) bekleyen
        // devredilmiş girdiler en son `n_fc + f` çıktının içindedir: pencere bunu kapsar.
        let n_fc = self.config.effective_frame_delay();
        let pencere = (2 * n_fc).max(n_fc + self.cikti_f_en_cok) as u64;
        while let Some(&(sira, _)) = self.cikti_log.front() {
            if self.cikti_sayac.wrapping_sub(sira) >= pencere {
                self.cikti_log.pop_front();
            } else {
                break;
            }
        }
    }

    /// Yeni paket gönderiminin başlangıcı: paket başına çıktı sayacı (`f_paket`) sıfırlanır.
    pub(crate) fn cikti_paket_basla(&mut self) {
        self.cikti_f_paket = 0;
    }

    /// Bütçe ayarlı kipte (`n_fc > 1`), her kare gönderiminde (gösterilen/gösterilmeyen çözme
    /// görevi ya da `show_existing`; bu karenin herhangi bir çıktısı kuyruğa girmeden önce)
    /// dört çıktı kuyruğunun kapasitesini akışın kendisine bağlı hedefe önceden büyütür:
    /// `hedef = next_pow2(max(16 * n_fc + 16, (n_fc - 1) + n_fc + f_paket))`; `f_paket` bu
    /// pakette gönderilen kare sayısıdır (yalnız akışa bağlı; erken emeklilikle gelen eski
    /// kareler `n_fc` teriminde). Her gönderilen kare (başarısızı dâhil) en çok bir girdi ekler.
    /// Geri basınç kuralı gereği `len <= (n_fc - 1) + n_fc + f_paket <= hedef`. Hedef yalnız
    /// artar; kapasite `reserve_exact` ile önceden büyütülür. Sayım (`kalici_bayt`) gerçek
    /// kapasiteyi değil `hedef_max * girdi boyutu`nu kullanır: tüketim desenine ve zamanlamaya
    /// bağlı değildir.
    fn cikti_hazirla(&mut self) {
        let n_fc = self.config.effective_frame_delay();
        if n_fc <= 1 || self.config.allocation_limit.is_none() {
            return;
        }
        self.cikti_f_paket += 1;
        self.cikti_f_en_cok = self.cikti_f_en_cok.max(self.cikti_f_paket);
        let hedef = (16 * n_fc + 16)
            .max(2 * n_fc - 1 + self.cikti_f_paket)
            .next_power_of_two();
        self.cikti_kap_max = self.cikti_kap_max.max(hedef);
        let h = self.cikti_kap_max;
        macro_rules! buyut {
            ($q:expr) => {
                if $q.capacity() < h {
                    let ek = h - $q.len();
                    $q.reserve_exact(ek);
                }
            };
        }
        buyut!(self.outputs);
        buyut!(self.output_errors);
        buyut!(self.output_tools);
        buyut!(self.output_capi_meta);
    }

    /// Çıktı kuyruğu dolu mu (geri basınç): yalnız `allocation_limit` ayarlıyken ve `n_fc > 1`
    /// iken kuyrukta `n_fc` ya da daha çok çıktı bekliyorsa `true` (bkz. [`Error::TryAgain`]).
    pub(crate) fn cikti_kuyrugu_dolu(&self) -> bool {
        let n_fc = self.config.effective_frame_delay();
        self.config.allocation_limit.is_some() && n_fc > 1 && self.outputs.len() >= n_fc
    }

    /// `ek` bayt daha canlıyken yeni bütçe defteri.
    fn butce_defteri(&self, ek: usize) -> Butce {
        self.pipeline_butce.taban_guncelle(self.kalici_bayt());
        Butce::alt_defter_tabanla(&self.pipeline_butce, ek)
    }

    #[inline]
    fn sync_shared_kalici(&self) {
        self.pipeline_butce.taban_guncelle(self.kalici_bayt());
    }

    /// Defterin tepesini çözücünün tepesine katar.
    fn tepe_kat(&mut self, butce: &Butce) {
        self.allocation_peak = self.allocation_peak.max(butce.tepe());
    }

    /// Bir `VecDeque<T>` kuyruğunda `needed_len` eleman için gereken `(ek_rezerv, ek_bayt)`
    /// çiftini **tahsis yapmadan** hesaplar.
    fn plan_grow_deque<T>(q: &VecDeque<T>, needed_len: usize) -> (usize, usize) {
        let old_cap = q.capacity();
        if needed_len <= old_cap {
            return (0, 0);
        }
        let target_cap = needed_len.next_power_of_two().max(4);
        let add_elems = target_cap.saturating_sub(q.len());
        let grow_bytes = target_cap
            .saturating_sub(old_cap)
            .saturating_mul(core::mem::size_of::<T>());
        (add_elems, grow_bytes)
    }

    fn apply_grow_deque<T>(q: &mut VecDeque<T>, add_elems: usize) -> Result<()> {
        if add_elems == 0 {
            return Ok(());
        }
        q.try_reserve_exact(add_elems)
            .map_err(|_| Error::AllocationFailed {
                requested: q
                    .len()
                    .saturating_add(add_elems)
                    .saturating_mul(core::mem::size_of::<T>()),
            })
    }

    /// Bir `Vec<T>` vektöründe `needed_len` eleman için gereken `(ek_rezerv, ek_bayt)`
    /// çiftini **tahsis yapmadan** hesaplar.
    fn plan_grow_vec<T>(v: &Vec<T>, needed_len: usize) -> (usize, usize) {
        let old_cap = v.capacity();
        if needed_len <= old_cap {
            return (0, 0);
        }
        let target_cap = old_cap.saturating_mul(2).max(4).max(needed_len);
        let add_elems = target_cap.saturating_sub(v.len());
        let grow_bytes = target_cap
            .saturating_sub(old_cap)
            .saturating_mul(core::mem::size_of::<T>());
        (add_elems, grow_bytes)
    }

    fn apply_grow_vec<T>(v: &mut Vec<T>, add_elems: usize) -> Result<()> {
        if add_elems == 0 {
            return Ok(());
        }
        v.try_reserve_exact(add_elems)
            .map_err(|_| Error::AllocationFailed {
                requested: v
                    .len()
                    .saturating_add(add_elems)
                    .saturating_mul(core::mem::size_of::<T>()),
            })
    }

    /// Çıktı kuyruklarına (`outputs`, `output_errors`, `output_tools`, `output_capi_meta`)
    /// (varsa `in_flight` içindeki bekleyen görevler dâhil) 1 öğe eklemeden önce kapasite
    /// büyümesini ve üstbilgi/ek metaveri baytlarını **önce** `butce.ayir` ile doğrular,
    /// ardından `try_reserve_exact` uygular.
    fn reserve_output_slot(
        &mut self,
        butce: &Butce,
        has_frame_hdr: bool,
        extra_meta_bytes: usize,
    ) -> Result<()> {
        let in_flight_len = self.in_flight.len();
        let (a0, b0) = Self::plan_grow_deque(&self.outputs, self.outputs.len() + in_flight_len + 1);
        let (a1, b1) = Self::plan_grow_deque(
            &self.output_errors,
            self.output_errors.len() + in_flight_len + 1,
        );
        let (a2, b2) = Self::plan_grow_deque(
            &self.output_tools,
            self.output_tools.len() + in_flight_len + 1,
        );
        let (a3, b3) = Self::plan_grow_deque(
            &self.output_capi_meta,
            self.output_capi_meta.len() + in_flight_len + 1,
        );
        let hdr_bytes = if has_frame_hdr {
            core::mem::size_of::<FrameHeader>()
        } else {
            0
        };
        let total = b0
            .saturating_add(b1)
            .saturating_add(b2)
            .saturating_add(b3)
            .saturating_add(hdr_bytes)
            .saturating_add(extra_meta_bytes);
        butce.ayir(total)?;
        Self::apply_grow_deque(&mut self.outputs, a0)?;
        Self::apply_grow_deque(&mut self.output_errors, a1)?;
        Self::apply_grow_deque(&mut self.output_tools, a2)?;
        Self::apply_grow_deque(&mut self.output_capi_meta, a3)?;
        Ok(())
    }

    /// `in_flight` kuyruğuna 1 öğe eklemeden önce kapasite büyümesini ve `extra_bytes`
    /// (`InFlightDecodeTask` veya `FrameHeader`) maliyetini **önce** `butce.ayir` ile doğrular.
    fn reserve_in_flight_slot(&mut self, butce: &Butce, extra_bytes: usize) -> Result<()> {
        let (add_elems, grow_bytes) =
            Self::plan_grow_deque(&self.in_flight, self.in_flight.len() + 1);
        butce.ayir(grow_bytes.saturating_add(extra_bytes))?;
        Self::apply_grow_deque(&mut self.in_flight, add_elems)?;
        Ok(())
    }

    /// `collect_diagnostics == true` iken `frame_outputs` ve `frame_output_flags`
    /// vektörlerinin kapasite büyümesini **önce** `butce.ayir` ile doğrular.
    fn reserve_diagnostics_frame_output(&mut self, butce: &Butce) -> Result<()> {
        if !self.collect_diagnostics {
            return Ok(());
        }
        let (a0, b0) = Self::plan_grow_vec(&self.frame_outputs, self.frame_outputs.len() + 1);
        let (a1, b1) =
            Self::plan_grow_vec(&self.frame_output_flags, self.frame_output_flags.len() + 1);
        butce.ayir(b0.saturating_add(b1))?;
        Self::apply_grow_vec(&mut self.frame_outputs, a0)?;
        Self::apply_grow_vec(&mut self.frame_output_flags, a1)?;
        Ok(())
    }

    /// `collect_diagnostics == true` iken `decoded_tools` vektörünün (uçuştaki `Decode`
    /// görevleri dâhil) kapasite büyümesini **önce** `butce.ayir` ile doğrular.
    fn reserve_diagnostics_decoded_tools(&mut self, butce: &Butce) -> Result<()> {
        if !self.collect_diagnostics {
            return Ok(());
        }
        let in_flight_decodes = self
            .in_flight
            .iter()
            .filter(|e| matches!(e, InFlightEntry::Decode(task) if task.collect_tools))
            .count();
        let (add_elems, grow_bytes) = Self::plan_grow_vec(
            &self.decoded_tools,
            self.decoded_tools.len() + in_flight_decodes + 1,
        );
        butce.ayir(grow_bytes)?;
        Self::apply_grow_vec(&mut self.decoded_tools, add_elems)?;
        Ok(())
    }

    /// Şimdiye kadar bütçe denetiminden geçen en büyük **sayılan canlı bayt**
    /// (tanılama, P38).
    ///
    /// Aynı girdi aynı yapılandırmayla yeniden çözülürse
    /// `allocation_limit = Some(allocation_peak())` bütün ayırmaları geçirir,
    /// bir bayt eksiği en az bir [`Error::BudgetExceeded`] üretir (sayım
    /// belirlenimlidir). Sayılan ve sayılmayan ayırmalar:
    /// `docs/baseline/kaynak-siniri.md`. [`Decoder::reset`] bu değeri
    /// sıfırlamaz.
    ///
    /// **Kareler arası boru hattı (`n_fc > 1`):** `P` ve `P − 1` sözleşmesi ile belirlenimlilik
    /// **bütçe ayarlı** koşuda geçerlidir. `P`, `allocation_limit = Some(büyük)` ile ölçülür
    /// (ör. `Some(1 << 40)`): bu kipte çıktı kuyruğu sınırlıdır ve paket `Error::TryAgain` ile
    /// geri çevrilebilir, böylece sayılan tepe tüketim zamanından bağımsızdır. Sınırsız
    /// (`None`) `n_fc > 1` koşuda geri basınç yoktur; tepe, çağıranın kareleri ne zaman
    /// tükettiğine bağlı olabilir ve `P` olarak kullanılmamalıdır. `n_fc = 1` için her iki kipte
    /// sayım aynıdır.
    #[must_use]
    pub fn allocation_peak(&self) -> usize {
        self.allocation_peak.max(self.pipeline_butce.tepe())
    }

    /// Tanılama: yalnız ayrıştırma kipi (varsayılan **kapalı**).
    ///
    /// Açıkken [`Decoder::send_packet`] OBU, sequence/frame header ve tile
    /// group ayrıştırmasını ve başlık düzeyi referans durumunu aynen yürütür;
    /// **piksel çözme yapılmaz**: her kare işi `Unsupported("yalnız
    /// ayrıştırma")` çıktısı üretir ve piksel referans yuvaları boşalır.
    /// Başlık dökümü araçları (harness `seqdump`/`framedump`) içindir: superres
    /// ve LR açıldıktan sonra büyük karelerin (ör. 8192×4320 4:4:4) çözümü
    /// başlık doğrulamasına bir şey katmadan dakikalar sürüyordu (S2c.3).
    /// Varsayılan yolun davranışını değiştirmez.
    #[doc(hidden)]
    pub fn set_parse_only(&mut self, on: bool) {
        self.parse_only = on;
    }

    /// Kare başlığı ve araç geçmişi tanılama kayıtlarını (`drain_frame_headers`,
    /// `drain_frame_output_flags`, `pending_frame_headers`, `decoded_tool_counts`)
    /// etkinleştirir veya kapatır (varsayılan: `false`).
    ///
    /// Uzun ömürlü akışlarda bellek büyümesini önlemek için varsayılan olarak
    /// kapalıdır; [`Decoder::last_tool_counts`], [`Decoder::decoded_frames`] ve
    /// [`Decoder::frames_completed`] gibi `O(1)` sayaçlar bu ayardan bağımsız
    /// olarak her zaman güncellenir. Açıldığında yeni gönderilen kareler kaydedilir.
    pub fn set_collect_diagnostics(&mut self, enable: bool) {
        self.collect_diagnostics = enable;
    }

    /// Kare-bazlı tanılama geçmişinin toplanıp toplanmadığını döndürür.
    #[must_use]
    pub const fn collect_diagnostics(&self) -> bool {
        self.collect_diagnostics
    }

    /// Etkin halka içi filtreleri (`DEBLOCK`, `CDEF`, `RESTORATION`) ayarlar.
    pub fn set_inloop_filters(&mut self, filters: InloopFilters) {
        self.inloop_filters = filters;
    }

    /// Etkin halka içi filtre maskesini döndürür.
    #[must_use]
    pub const fn inloop_filters(&self) -> InloopFilters {
        self.inloop_filters
    }

    /// Çözülecek kare türleri filtresini (`All`, `Reference`, `Intra`, `Key`) ayarlar.
    pub fn set_decode_frame_type(&mut self, frame_type: DecodeFrameType) {
        self.decode_frame_type = frame_type;
    }

    /// C-ABI `dav1d` deterministik `n_fc` halka tamponu gecikmesini (`out_delayed[0..n_fc]`)
    /// etkinleştirir veya kapatır (`dav1d_open` içinde etkinleştirilir; saf Rust API varsayılan `false`).
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn set_capi_strict_frame_delay(&mut self, enable: bool) {
        self.capi_strict_frame_delay = enable;
    }

    /// C-ABI `Dav1dLogger.callback` uyarı günlüğü biriktirmesini etkinleştirir veya kapatır.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn set_capi_log_enabled(&mut self, enable: bool) {
        self.capi_log_enabled = enable;
    }

    /// Geçerli kare türü filtresini döndürür.
    #[must_use]
    pub const fn decode_frame_type(&self) -> DecodeFrameType {
        self.decode_frame_type
    }

    /// `dav1d` `src/obu.c:1531-1543` (`show_existing_frame`) kare türü süzgeci.
    #[inline]
    fn should_skip_show_existing(&self, frame_type: FrameType) -> bool {
        match frame_type {
            FrameType::Inter | FrameType::Switch => {
                matches!(
                    self.decode_frame_type,
                    DecodeFrameType::Intra | DecodeFrameType::Key
                )
            }
            FrameType::Intra => self.decode_frame_type == DecodeFrameType::Key,
            FrameType::Key => false,
        }
    }

    /// `dav1d` `src/obu.c:1641-1657` normal kare türü süzgeci.
    #[inline]
    fn should_skip_frame(&self, frame_type: FrameType, refresh_frame_flags: u8) -> bool {
        match frame_type {
            FrameType::Inter | FrameType::Switch => {
                matches!(
                    self.decode_frame_type,
                    DecodeFrameType::Intra | DecodeFrameType::Key
                ) || (self.decode_frame_type == DecodeFrameType::Reference
                    && refresh_frame_flags == 0)
            }
            FrameType::Intra => {
                self.decode_frame_type == DecodeFrameType::Key
                    || (self.decode_frame_type == DecodeFrameType::Reference
                        && refresh_frame_flags == 0)
            }
            FrameType::Key => false,
        }
    }

    /// Girdi paketini OBU'lara böler ve işler (dav1d `dav1d_send_data` +
    /// `gen_picture`, `src/lib.c:412-457`).
    ///
    /// Paket **bir veya birden çok OBU** içerebilir; `obu_has_size_field = 0`
    /// olan OBU paketin kalanını kaplar. OBU'lar sırayla uygulanır; tamamlanan
    /// kare **hemen** çözülür (dav1d `dav1d_submit_frame`, `n_fc == 1`).
    ///
    /// # Hatalar
    ///
    /// - [`Error::InvalidState`]: [`DecoderState::Draining`] durumunda çağrıldı
    ///   (`flush()` sonrası yeni paket kabul edilmez; önce `reset()`).
    /// - [`Error::Bitstream`] / [`Error::InvalidData`] / [`Error::Unsupported`]:
    ///   bir OBU ayrıştırılamadı ya da tamamlanan kare çözülemedi. dav1d gibi
    ///   paketin **kalanı atılır**, hatadan önceki OBU'ların etkisi (ve
    ///   çıktıları) kalır (`src/lib.c:416-431`).
    /// - [`Error::TryAgain`]: yalnız `allocation_limit` ayarlıyken ve `n_fc > 1` iken, çıktı
    ///   kuyruğu doluysa. Paket **hiç tüketilmez**, durum değişmez; önce
    ///   [`Decoder::receive_frame`] ile kare alıp **aynı paketi** yeniden gönderin
    ///   (dav1d `dav1d_send_data` `EAGAIN`).
    pub fn send_packet(&mut self, packet: &Packet<'_>) -> Result<()> {
        self.send_packet_capi(packet, 0)
    }

    /// C-ABI (`dav1d_send_data`) için paket kimlik etiketiyle (`packet_tag`) paket işler.
    pub(crate) fn send_packet_capi(&mut self, packet: &Packet<'_>, packet_tag: u64) -> Result<()> {
        if self.state != DecoderState::Ready {
            return Err(Error::InvalidState(
                "flush sonrası send_packet: önce reset() çağrılmalı",
            ));
        }
        if self.cikti_kuyrugu_dolu() {
            return Err(Error::TryAgain);
        }
        self.cikti_paket_basla();
        self.last_error_packet_tag = None;
        self.parse.current_packet_tag = packet_tag;
        self.parse.current_packet_timestamp = packet.timestamp();
        let data = packet.data();
        let opts = ParseOpts {
            frame_size_limit: self.config.frame_size_limit,
            strict: self.config.strict_std_compliance,
        };
        let mut offset = 0usize;
        let res = loop {
            match split_next_with(data, &mut offset, opts.strict) {
                Ok(Some(obu)) => {
                    if let Err(err) = self.process_obu(&obu, opts, None) {
                        break Err(err);
                    }
                }
                Ok(None) => break Ok(()),
                Err(err) => break Err(err),
            }
        };
        self.sync_shared_kalici();
        res
    }

    /// C-ABI (`gen_picture`) için verilen paket diliminden tam olarak bir OBU ayırıp işler.
    ///
    /// - `Ok(true)`: bir OBU işlendi ve `*offset` ilerletildi.
    /// - `Ok(false)`: dilimde işlenecek başka OBU kalmadı.
    /// - `Err(err)`: OBU ayrıştırma veya kare çözme hatası.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn step_one_obu_capi(
        &mut self,
        data: &[u8],
        offset: &mut usize,
        timestamp: Option<i64>,
        packet_tag: u64,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<bool> {
        if self.state != DecoderState::Ready {
            return Err(Error::InvalidState(
                "flush sonrası send_packet: önce reset() çağrılmalı",
            ));
        }
        self.last_error_packet_tag = None;
        self.parse.current_packet_tag = packet_tag;
        self.parse.current_packet_timestamp = timestamp;
        let opts = ParseOpts {
            frame_size_limit: self.config.frame_size_limit,
            strict: self.config.strict_std_compliance,
        };
        let res = match split_next_with(data, offset, opts.strict) {
            Ok(Some(obu)) => {
                self.process_obu(&obu, opts, prealloc)?;
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(err) => Err(err),
        };
        self.sync_shared_kalici();
        res
    }

    /// Tek OBU (dav1d `dav1d_parse_obus`, `src/obu.c:1169-1694`).
    fn process_obu(
        &mut self,
        obu: &Obu<'_>,
        opts: ParseOpts,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<()> {
        match obu.header.obu_type {
            ObuType::SequenceHeader => {
                let header = SequenceHeader::parse_with(
                    obu.payload,
                    SequenceHeaderParseOptions {
                        strict_std_compliance: opts.strict,
                    },
                )
                .map_err(|err| rebase_payload_error(err, obu.payload_offset_bits()))?;
                let op_index = header.operating_point_index(self.config.operating_point);
                let idc = header.operating_points[op_index].idc;
                self.parse.operating_point_idc = idc;
                let spatial_mask = idc >> 8;
                self.parse.max_spatial_id = if spatial_mask == 0 {
                    0
                } else {
                    15 - (spatial_mask.leading_zeros() as u8)
                };
                match self.parse.sequence_header.as_ref() {
                    // dav1d `src/obu.c:1234-1236`: ilk dizi başlığı yalnız
                    // bekleyen kareyi temizler (yuvalar `dav1d_flush` /
                    // `reset` ile zaten boştur).
                    None => {
                        self.parse.header_state.clear_current();
                        self.parse.pending_groups.clear();
                        self.parse.first_tile_packet_tag = 0;
                        self.parse.first_tile_packet_timestamp = None;
                        self.parse.dangling_show_existing = None;
                        self.parse.pending_event_flags |= 1;
                    }
                    // dav1d `src/obu.c:1239-1252`: farklı dizi → bekleyen kare
                    // ve referans yuvaları (başlık + piksel) temizlenir.
                    Some(previous) if !previous.same_coded_sequence(&header) => {
                        let mut first_err = None;
                        while !self.in_flight.is_empty() {
                            if let Err(e) = self.retire_front_in_flight(true)
                                && first_err.is_none()
                            {
                                first_err = Some(e);
                            }
                        }
                        self.parse.header_state.reset();
                        self.parse.pending_groups.clear();
                        self.parse.first_tile_packet_tag = 0;
                        self.parse.first_tile_packet_timestamp = None;
                        self.parse.dangling_show_existing = None;
                        self.parse.content_light = None;
                        self.parse.mastering_display = None;
                        self.parse.pending_event_flags |= 1;
                        self.pixel_refs = [None, None, None, None, None, None, None, None];
                        self.slot_promises = Vaatler::bos();
                        self.golge_g = [0; 8];
                        self.golge_d = [0; 8];
                        self.pool.clear_buf_pool();
                        self.pipeline_butce.taban_guncelle(self.kalici_bayt());
                        self.parse.sequence_header_arc = Some(Arc::new(header.clone()));
                        self.parse.sequence_header = Some(header);
                        self.parse.sequence_header_updates += 1;
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                        return Ok(());
                    }
                    Some(previous) => {
                        if previous.operating_parameter_info != header.operating_parameter_info {
                            self.parse.pending_event_flags |= 2;
                        }
                    }
                }
                self.parse.sequence_header_arc = Some(Arc::new(header.clone()));
                self.parse.sequence_header = Some(header);
                self.parse.sequence_header_updates += 1;
            }
            ObuType::TemporalDelimiter => {
                self.parse.pending_new_temporal_unit = true;
            }
            _ => {
                // dav1d `src/obu.c:1201-1208`: seçili operating point dışındaki
                // katmanın OBU'su sonu denetimi de yapılmadan atlanır.
                if let Some(extension) = obu.header.extension
                    && self.parse.operating_point_idc != 0
                {
                    let idc = self.parse.operating_point_idc;
                    let in_temporal_layer = (idc >> extension.temporal_id) & 1 != 0;
                    let in_spatial_layer = (idc >> (extension.spatial_id + 8)) & 1 != 0;
                    if !in_temporal_layer || !in_spatial_layer {
                        self.parse.layer_obus_skipped += 1;
                        return Ok(());
                    }
                }
                match obu.header.obu_type {
                    ObuType::FrameHeader | ObuType::RedundantFrameHeader | ObuType::Frame => {
                        self.process_frame_header_obu(obu, opts, prealloc)?;
                    }
                    ObuType::TileGroup => {
                        self.process_tile_group(obu.payload, obu.payload_offset_bits(), prealloc)?;
                    }
                    ObuType::Metadata => self.process_metadata_obu(obu, opts.strict)?,
                    ObuType::Padding => {}
                    other => {
                        if self.capi_log_enabled && self.parse.capi_warnings.len() < 64 {
                            self.parse.capi_warnings.push(format!(
                                "Unknown OBU type {} of size {}",
                                other.raw(),
                                obu.payload.len()
                            ));
                        }
                    }
                }
            }
        }
        // dav1d `src/obu.c:1527-1548`: bekleyen `show_existing` başlığı her OBU
        // sonunda (yeniden) uygulanır.
        if self.parse.sequence_header.is_some()
            && let Some(slot) = self.parse.dangling_show_existing
        {
            self.show_existing(slot, opts)?;
        }
        Ok(())
    }

    /// `parse_frame_hdr()` (+ frame OBU ise tile group), dav1d
    /// `src/obu.c:1264-1321`.
    fn process_frame_header_obu(
        &mut self,
        obu: &Obu<'_>,
        opts: ParseOpts,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<()> {
        let is_frame_obu = obu.header.obu_type == ObuType::Frame;
        // dav1d `src/obu.c:1264-1265`: redundant frame header, bekleyen bir
        // başlık (bekleyen `show_existing` dâhil) varsa yok sayılır.
        if obu.header.obu_type == ObuType::RedundantFrameHeader
            && (self.parse.header_state.current().is_some()
                || self.parse.dangling_show_existing.is_some())
        {
            return Ok(());
        }
        let Some(sequence_header) = self.parse.sequence_header.as_ref() else {
            return Err(payload_error(
                obu,
                BitstreamErrorKind::InvalidFrameHeader(
                    "frame header: sequence header yok (obu.c 1266)",
                ),
            ));
        };
        // Yeni başlık önceki bekleyen kareyi geçersiz kılar (dav1d
        // `c->frame_hdr` aynı tampona yeniden ayrıştırılır, `src/obu.c:1279-1282`).
        self.parse.dangling_show_existing = None;
        let extension = obu.header.extension;
        let (temporal_id, spatial_id) =
            extension.map_or((0, 0), |ext| (ext.temporal_id, ext.spatial_id));
        let mut reader = BitReader::new(obu.payload);
        let parsed = {
            let ctx = FrameHeaderContext {
                sequence_header,
                refs: self.parse.header_state.refs(),
                temporal_id,
                spatial_id,
                strict_std_compliance: opts.strict,
            };
            FrameHeader::parse(&mut reader, &ctx)
        };
        let header = match parsed {
            Ok(header) => header,
            Err(err) => {
                // dav1d `src/obu.c:1283-1286`: `c->frame_hdr = NULL`.
                self.parse.header_state.clear_current();
                self.parse.pending_groups.clear();
                self.parse.first_tile_packet_tag = 0;
                self.parse.first_tile_packet_timestamp = None;
                return Err(rebase_payload_error(err, obu.payload_offset_bits()));
            }
        };
        self.parse.frame_header_parses += 1;
        // dav1d `src/obu.c:1287-1290`: eski tile verisi atılır.
        self.parse.header_state.clear_current();
        self.parse.pending_groups.clear();
        self.parse.first_tile_packet_tag = 0;
        self.parse.first_tile_packet_timestamp = None;
        if !is_frame_obu {
            // dav1d `src/obu.c:1291-1298`: frame header OBU'sunda trailing bits.
            reader
                .read_trailing_bits(opts.strict)
                .map_err(|err| rebase_payload_error(err, obu.payload_offset_bits()))?;
        }
        // dav1d `src/obu.c:1300-1307`: sıfırdan farklı `frame_size_limit`,
        // `width[1] * height` sınırı aşan başlığı reddeder (`ERANGE`).
        if frame_size_exceeds(header.width[1], header.height, opts.frame_size_limit) {
            if self.capi_strict_frame_delay {
                self.parse.last_frame_size_limit_exceeded =
                    Some((header.width[1], header.height, opts.frame_size_limit));
            }
            return Err(payload_error(
                obu,
                BitstreamErrorKind::InvalidFrameHeader(
                    "kare boyutu frame_size_limit sınırını aşıyor (obu.c 1300-1307)",
                ),
            ));
        }
        if !is_frame_obu {
            if header.show_existing_frame {
                // Gösterim OBU sonu denetiminde yapılır (`process_obu`).
                self.parse.dangling_show_existing = Some(usize::from(header.existing_frame_idx));
            } else {
                self.parse.header_state.set_current(header);
            }
            return Ok(());
        }
        // dav1d `src/obu.c:1311-1315`: OBU_FRAME show_existing_frame taşıyamaz.
        if header.show_existing_frame {
            return Err(payload_error(
                obu,
                BitstreamErrorKind::InvalidFrameHeader(
                    "frame OBU show_existing_frame taşıyamaz (obu.c 1311-1315)",
                ),
            ));
        }
        // OBU_FRAME: başlık bekleyen kare olur, bayt hizalanır, kalan baytlar
        // tile grubudur (dav1d `src/obu.c:1317-1321`, fall-through).
        self.parse.header_state.set_current(header);
        reader.align_to_byte();
        let start_byte = reader.byte_position();
        let Some(tile_payload) = obu.payload.get(start_byte..) else {
            return Err(payload_error(
                obu,
                BitstreamErrorKind::InvalidFrameHeader("frame OBU: tile verisi sınırı aşıldı"),
            ));
        };
        self.process_tile_group(
            tile_payload,
            obu.payload_offset_bits() + start_byte * 8,
            prealloc,
        )
    }

    /// `DAV1D_OBU_TILE_GRP` (`src/obu.c:1322-1352`) + kare tamamlanınca çözüm
    /// (`src/obu.c:1640-1666`).
    fn process_tile_group(
        &mut self,
        payload: &[u8],
        bit_base: usize,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<()> {
        let Some(current) = self.parse.header_state.current() else {
            return Err(BitstreamError::new(
                BitstreamErrorKind::InvalidTileGroup(
                    "tile group: bekleyen frame header yok (obu.c 1323)",
                ),
                bit_base,
            )
            .into());
        };
        let skip_frame = self.should_skip_frame(current.frame_type, current.refresh_frame_flags);
        let (start, end, data_offset) = tile_group_header(payload, current)
            .map_err(|err| rebase_payload_error(err, bit_base))?;
        // dav1d `src/obu.c:1341-1349`: sıra bozuksa birikim sıfırlanır, bekleyen
        // kare kalır.
        if start > end || usize::from(start) != self.parse.header_state.n_tiles() {
            self.parse.header_state.reset_tiles();
            self.parse.pending_groups.clear();
            self.parse.first_tile_packet_tag = 0;
            self.parse.first_tile_packet_timestamp = None;
            return Err(BitstreamError::new(
                BitstreamErrorKind::InvalidTileGroup(
                    "tile group sırası bozuk: start > end ya da start != önceki tile sayısı (obu.c 1341-1349)",
                ),
                bit_base,
            )
            .into());
        }
        // `dav1d` (`src/obu.c:1338` + `src/picture.c:192,212,219`): karenin paket
        // metaverisi (`timestamp`, `offset`, `size`, `user_data`) her zaman ilk karo
        // grubunu (`start == 0`) taşıyan paketten (`tile[0].data.m`) alınır.
        if start == 0 {
            self.parse.first_tile_packet_tag = self.parse.current_packet_tag;
            self.parse.first_tile_packet_timestamp = self.parse.current_packet_timestamp;
        }
        if let Ok(info) = parse_tile_group(payload, current) {
            self.parse.tile_bytes_skipped += info.data_bytes as u64;
            self.parse.last_tile_group = Some(info);
        }
        // `decode_frame_type` ile atlanacak karelerde karo verisi kopyalanmaz;
        // yine de başlık ve karo grubu sınırları tam doğrulanır (`dav1d` `obu.c:1640-1688`).
        if !skip_frame {
            // P38: tile verisinin kopyası bütçe defterinden (düşebilir); aşımda
            // grup eklenmez, bekleyen kare tamamlanmaz.
            let old_cap = self.parse.pending_groups.capacity();
            let grow_entries = if self.parse.pending_groups.len() == old_cap {
                old_cap.max(4)
            } else {
                0
            };
            let elem_bytes = core::mem::size_of::<TileGroupRaw>();
            let vec_grow_bytes =
                grow_entries
                    .checked_mul(elem_bytes)
                    .ok_or(Error::SizeOverflow {
                        stage: crate::error::SizeStage::TotalAllocation,
                        lhs: grow_entries,
                        rhs: elem_bytes,
                    })?;
            let butce = self.butce_defteri(0);
            let res = butce
                .ayir(vec_grow_bytes)
                .and_then(|()| butce.kopya(&payload[data_offset..]));
            self.tepe_kat(&butce);
            let data = res?;
            if self.parse.pending_groups.len() == old_cap {
                self.parse
                    .pending_groups
                    .try_reserve_exact(grow_entries)
                    .map_err(|_| Error::AllocationFailed {
                        requested: old_cap
                            .saturating_add(grow_entries)
                            .saturating_mul(elem_bytes),
                    })?;
            }
            self.parse
                .pending_groups
                .push(TileGroupRaw { start, end, data });
        }
        self.parse
            .header_state
            .add_tiles(usize::from(end - start) + 1);
        self.parse.tile_groups_processed += 1;

        let expected = usize::from(current_tiles(&self.parse.header_state));
        if expected == 0 || self.parse.header_state.n_tiles() != expected {
            return Ok(());
        }
        // Geri alma görüntüsü yalnız yenilenen yuvaların eski başlıklarıdır (taşınır, kopyalanmaz);
        // `restore_slots` her yerde `refresh_frame_flags` maskesiyle çağrılır.
        let Some(header) = self
            .parse
            .header_state
            .complete_frame_geri_al(&mut self.parse.geri_al)
        else {
            return Ok(());
        };
        let frame_pkt = FramePacketInfo {
            tag: self.parse.first_tile_packet_tag,
            timestamp: self.parse.first_tile_packet_timestamp,
        };
        self.parse.first_tile_packet_tag = 0;
        self.parse.first_tile_packet_timestamp = None;
        if self.should_skip_frame(header.frame_type, header.refresh_frame_flags) {
            // `dav1d` `src/obu.c:1641-1688`: atlanan karenin referans başlık yuvaları
            // (`header_state`) güncellenmiş olarak kalır, karşılık gelen piksel/vaat
            // yuvaları ise temizlenir; böylece sonraki `show_existing_frame` başlıkları
            // gerçek kare türünü görür ve yanlışlıkla eski KEY karesini tekrarlamaz.
            for slot in 0..8 {
                if header.refresh_frame_flags & (1 << slot) != 0 {
                    self.pixel_refs[slot] = None;
                    self.slot_promises.yaz(slot, None);
                    self.golge_g[slot] = 0;
                }
            }
            self.parse.pending_groups.clear();
            return Ok(());
        }
        if self.collect_diagnostics {
            let butce = self.butce_defteri(0);
            let res = self.reserve_diagnostics_frame_output(&butce);
            self.tepe_kat(&butce);
            res?;
            self.frame_outputs.push(header.clone());
            self.frame_output_flags.push(header.show_frame);
        }
        self.parse.frames_completed += 1;
        let groups = core::mem::take(&mut self.parse.pending_groups);
        let seq = self.parse.sequence_header.clone();
        self.decode_completed(header, groups, seq.as_ref(), frame_pkt, prealloc)
    }

    /// Tamamlanan kareyi çözer (`n_fc == 1` senkron hızlı yol veya `n_fc >= 2`
    /// kareler arası asenkron boru hattı; dav1d `dav1d_submit_frame` + `dav1d_decode_frame`).
    ///
    /// - Erken hata (eksik/uyumsuz referans, `src/decode.c:3452-3478`): yuvalar
    ///   **değişmez** — başlık yuvaları `ParseState::geri_al` görüntüsünden geri yüklenir.
    /// - Geç hata (tile boyutu `src/decode.c:3163-3174`, tile çözme
    ///   `src/decode.c:2749-2750`): yenilenen yuvalar boşaltılır
    ///   (`src/decode.c:3704-3716`).
    fn decode_completed(
        &mut self,
        header: FrameHeader,
        groups: Vec<TileGroupRaw>,
        seq: Option<&SequenceHeader>,
        frame_pkt: FramePacketInfo,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<()> {
        if self.parse_only {
            while !self.in_flight.is_empty() {
                let _ = self.retire_front_in_flight(true);
            }
            const PARSE_ONLY_MSG: &str = "yalnız ayrıştırma kipi";
            let butce = self.butce_defteri(tile_groups_bytes(&groups));
            let res = self.reserve_output_slot(&butce, false, PARSE_ONLY_MSG.len());
            self.tepe_kat(&butce);
            res?;
            let mut err_msg = String::new();
            err_msg
                .try_reserve_exact(PARSE_ONLY_MSG.len())
                .map_err(|_| Error::AllocationFailed {
                    requested: PARSE_ONLY_MSG.len(),
                })?;
            err_msg.push_str(PARSE_ONLY_MSG);
            self.unsupported_frames += 1;
            for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                if header.refresh_frame_flags & (1 << slot) != 0 {
                    *reference = None;
                }
            }
            for slot in 0..8 {
                if header.refresh_frame_flags & (1 << slot) != 0 {
                    self.slot_promises.yaz(slot, None);
                }
            }
            self.outputs
                .push_back(OutputEntry::Unsupported("yalnız ayrıştırma"));
            self.outputs_pushed += 1;
            self.output_errors.push_back(Some(err_msg));
            self.output_tools.push_back(None);
            self.output_capi_meta.push_back(OutputCapiMeta::default());
            return Ok(());
        }
        let Some(seq) = seq else {
            return Err(Error::Unsupported("sequence header yok"));
        };
        if self.config.effective_frame_delay() > 1 {
            return self.decode_completed_pipeline(header, groups, seq, frame_pkt, prealloc);
        }
        let early = frame_format(seq).and_then(|(chroma, bd)| {
            validate_frame_refs(&header, chroma, bd, &self.pixel_refs)?;
            Ok((chroma, bd))
        });
        let (early_chroma, early_bd) = match early {
            Ok(pair) => pair,
            Err(err) => {
                self.parse
                    .header_state
                    .restore_slots(&self.parse.geri_al, header.refresh_frame_flags);
                self.unsupported_frames += 1;
                self.last_decode_error = Some(format!("{err}"));
                self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                return Err(err);
            }
        };
        let want_output = header.show_frame || self.config.output_invisible_frames;
        let need_capi_pic = want_output || header.refresh_frame_flags != 0;
        let prealloc_id = if need_capi_pic && let Some(cb) = prealloc {
            let is_alive =
                |id: u64| self.has_pending_prealloc_id(id) || self.has_ref_slot_prealloc_id(id);
            let req = PreallocRequest {
                width: header.width[1] as usize,
                height: header.height as usize,
                chroma: early_chroma,
                bit_depth: early_bd,
                seq_hdr: Some(seq),
                frame_hdr: &header,
                content_light: if header.show_frame {
                    self.parse.content_light
                } else {
                    None
                },
                mastering_display: if header.show_frame {
                    self.parse.mastering_display
                } else {
                    None
                },
                itut_t35: if header.show_frame {
                    &self.parse.itut_t35
                } else {
                    &[]
                },
                packet_tag: frame_pkt.tag,
                is_prealloc_id_alive: &is_alive,
            };
            match cb(&req) {
                Ok(id) => id,
                Err(err) => {
                    self.parse
                        .header_state
                        .restore_slots(&self.parse.geri_al, header.refresh_frame_flags);
                    self.unsupported_frames += 1;
                    self.last_decode_error = Some(format!("{err}"));
                    self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                    return Err(err);
                }
            }
        } else {
            0
        };
        #[cfg(feature = "msac-trace")]
        {
            crate::trace::frame(
                u32::from(header.frame_type.raw()),
                u32::try_from(header.width[0]).unwrap_or(0),
                u32::try_from(header.height).unwrap_or(0),
                u32::from(seq.sb128),
            );
        }
        // P38: kare içi ayırmalar bütçe defterinden; taban, kare dışındaki
        // sayılan ayırmalar + bu karenin tile verisi (`groups`).
        let grup_bayti = tile_groups_bytes(&groups);
        let butce = self.butce_defteri(grup_bayti);
        let inloop_filters = self.inloop_filters;
        let strict = self.config.strict_std_compliance;
        let decoded = split_tile_groups(&groups, &header, &butce).and_then(|tiles| {
            decode_frame(
                seq,
                &header,
                &tiles,
                &self.dsp,
                &self.pixel_refs,
                &butce,
                &self.pool,
                inloop_filters,
                strict,
                // Çıktı karesine grain uygulanacaksa şablonlar kare çözülürken üretilebilir.
                self.config.apply_grain
                    && want_output
                    && crate::decode::filmgrain::has_grain(&header.film_grain.data),
                Some(&self.cancel_flag),
                None,
                false,
            )
        });
        self.tepe_kat(&butce);
        drop(butce);
        let mc_identity = seq.mtrx == 0;
        let has_limit = self.config.allocation_limit.is_some();

        // `4.A.1`: Referans olarak saklanmayan (`refresh_frame_flags == 0`) karelerde
        // ikincil `Frame` veya `RefFrame` ayırmadan `decoded.pic` doğrudan yerinde
        // (`in-place`) çıktı `Frame`'ine dönüştürülür ve şerit bazlı Film Grain uygulanır.
        if header.refresh_frame_flags == 0 {
            let decoded = match decoded {
                Ok(d) => d,
                Err(err) => {
                    self.unsupported_frames += 1;
                    self.last_decode_error = Some(format!("{err}"));
                    self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                    return Err(err);
                }
            };
            let decoded_tools = decoded.tools;
            let (pic, chroma, bd, segmap, tmvs, grain_prep) = (
                decoded.pic,
                decoded.chroma,
                decoded.bd,
                decoded.segmap,
                decoded.tmvs,
                decoded.grain_prep,
            );
            self.pool
                .buf_pool()
                .recycle_segmap_tmvs(segmap, tmvs, has_limit);
            let cikti = if want_output {
                let out_butce = self.butce_defteri(grup_bayti.saturating_add(pic.bayt()));
                let mut tools = decoded_tools;
                let frame_res = build_output_frame_in_place(
                    self.config.apply_grain,
                    &self.dsp,
                    &self.pool,
                    pic,
                    chroma,
                    bd,
                    &header.film_grain,
                    mc_identity,
                    self.outputs_pushed,
                    &mut tools,
                    &out_butce,
                    grain_prep,
                )
                .and_then(|frame| {
                    self.reserve_diagnostics_decoded_tools(&out_butce)?;
                    self.reserve_output_slot(&out_butce, true, 0)?;
                    Ok(frame)
                });
                self.tepe_kat(&out_butce);
                match frame_res {
                    Ok(frame) => Some((frame, tools)),
                    Err(err) => {
                        self.unsupported_frames += 1;
                        self.last_decode_error = Some(format!("{err}"));
                        self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                        return Err(err);
                    }
                }
            } else {
                if self.collect_diagnostics {
                    let diag_butce = self.butce_defteri(grup_bayti);
                    let res = self.reserve_diagnostics_decoded_tools(&diag_butce);
                    self.tepe_kat(&diag_butce);
                    if let Err(err) = res {
                        self.pool.buf_pool().recycle_pic(pic, has_limit);
                        self.unsupported_frames += 1;
                        self.last_decode_error = Some(format!("{err}"));
                        self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                        return Err(err);
                    }
                }
                self.pool.buf_pool().recycle_pic(pic, has_limit);
                None
            };
            self.decoded_frames += 1;
            self.last_tools = Some(decoded_tools);
            if self.collect_diagnostics {
                self.decoded_tools.push(decoded_tools);
            }
            let frame_event_flags = self.parse.pending_event_flags;
            let new_temporal_unit = core::mem::take(&mut self.parse.pending_new_temporal_unit);
            let itut_t35 = if header.show_frame {
                core::mem::take(&mut self.parse.itut_t35)
            } else {
                Vec::new()
            };
            if let Some((mut frame, tools)) = cikti {
                if header.spatial_id == self.parse.max_spatial_id {
                    self.parse.pending_event_flags = 0;
                }
                if frame_pkt.timestamp.is_some() {
                    frame.metadata_mut().timestamp = frame_pkt.timestamp;
                }
                let show = header.show_frame;
                let capi_meta = OutputCapiMeta {
                    seq_hdr: self.parse.sequence_header_arc.clone(),
                    frame_hdr: Some(Arc::new(header)),
                    content_light: if show { self.parse.content_light } else { None },
                    mastering_display: if show {
                        self.parse.mastering_display
                    } else {
                        None
                    },
                    itut_t35,
                    event_flags: frame_event_flags,
                    packet_tag: frame_pkt.tag,
                    new_temporal_unit,
                    prealloc_id,
                    is_show_existing: false,
                    sira: 0,
                };
                self.outputs.push_back(OutputEntry::Frame(frame));
                self.outputs_pushed += 1;
                self.output_errors.push_back(None);
                self.output_tools.push_back(Some(tools));
                self.output_capi_meta.push_back(capi_meta);
            }
            return Ok(());
        }

        // Çıktı kopyası (grain'li ya da düz) yuvalar değişmeden **önce**
        // ayrılır: bütçe/ayırma hatası geç hata gibi işlenir, yarım kare
        // yuvaya ya da çıktıya girmez.
        // Bütçe sınırı yokken grain'siz çıktı referans karesini kopyasız
        // paylaşır; kare `RefFrame` kurulduktan sonra (yuvalardan önce) üretilir.
        let share_out = want_output
            && !has_limit
            && !(self.config.apply_grain
                && crate::decode::filmgrain::has_grain(&header.film_grain.data));
        let decoded = decoded.and_then(|mut decoded| {
            let out_butce = self.butce_defteri(grup_bayti.saturating_add(decoded.bayt()));
            if !want_output {
                let res = self.reserve_diagnostics_decoded_tools(&out_butce);
                self.tepe_kat(&out_butce);
                res?;
                return Ok((decoded, None));
            }
            if share_out {
                let tools = decoded.tools;
                let res = Frame::plane_byte_lens_and_total(
                    decoded.pic.width,
                    decoded.pic.height,
                    decoded.chroma,
                    decoded.bd,
                )
                .and_then(|(_, total)| out_butce.ayir(total))
                .and_then(|()| self.reserve_diagnostics_decoded_tools(&out_butce))
                .and_then(|()| self.reserve_output_slot(&out_butce, true, 0));
                self.tepe_kat(&out_butce);
                res?;
                return Ok((decoded, Some((None, tools))));
            }
            let mut tools = decoded.tools;
            let grain_prep = decoded.grain_prep.take();
            let frame_res = build_output_frame_from_mut_pic(
                self.config.apply_grain,
                &self.dsp,
                &self.pool,
                &mut decoded.pic,
                decoded.chroma,
                decoded.bd,
                &header.film_grain,
                mc_identity,
                self.outputs_pushed,
                &mut tools,
                &out_butce,
                grain_prep,
            )
            .and_then(|frame| {
                self.reserve_diagnostics_decoded_tools(&out_butce)?;
                self.reserve_output_slot(&out_butce, true, 0)?;
                Ok(frame)
            });
            self.tepe_kat(&out_butce);
            Ok((decoded, Some((Some(frame_res?), tools))))
        });
        let (decoded, cikti) = match decoded {
            Ok(decoded) => decoded,
            Err(err) => {
                self.parse
                    .header_state
                    .clear_slots(header.refresh_frame_flags);
                for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                    if header.refresh_frame_flags & (1 << slot) != 0 {
                        *reference = None;
                    }
                }
                self.unsupported_frames += 1;
                self.last_decode_error = Some(format!("{err}"));
                self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                return Err(err);
            }
        };
        self.decoded_frames += 1;
        self.last_tools = Some(decoded.tools);
        if self.collect_diagnostics {
            self.decoded_tools.push(decoded.tools);
        }
        let frame_event_flags = self.parse.pending_event_flags;
        if want_output && header.spatial_id == self.parse.max_spatial_id {
            self.parse.pending_event_flags = 0;
        }
        let new_temporal_unit = core::mem::take(&mut self.parse.pending_new_temporal_unit);
        // Referans yuvası grain'siz `PicBuf`'u saklar (`src/lib.c:311-330`).
        let entry = Arc::new(RefFrame::from_decoded(
            decoded,
            header.clone(),
            mc_identity,
            prealloc_id,
            frame_event_flags,
            self.parse.sequence_header_arc.clone(),
            0,
        ));
        if !has_limit {
            entry.pic.havuz_bagla(self.pool.buf_pool_weak());
        }
        let cikti = match cikti {
            Some((Some(frame), tools)) => Some((frame, tools)),
            Some((None, mut tools)) => {
                let frame_res = match shared_output_frame(&self.pool, &entry) {
                    Some(frame) => Ok(frame),
                    None => {
                        let out_butce = self.butce_defteri(grup_bayti.saturating_add(entry.bayt()));
                        let res = build_output_frame_from_ref(
                            false,
                            &self.dsp,
                            &self.pool,
                            &entry,
                            self.outputs_pushed,
                            &mut tools,
                            &out_butce,
                        );
                        self.tepe_kat(&out_butce);
                        res
                    }
                };
                match frame_res {
                    Ok(frame) => Some((frame, tools)),
                    Err(err) => {
                        self.parse
                            .header_state
                            .clear_slots(header.refresh_frame_flags);
                        for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                            if header.refresh_frame_flags & (1 << slot) != 0 {
                                *reference = None;
                            }
                        }
                        if let Ok(rf) = Arc::try_unwrap(entry) {
                            self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
                        }
                        self.unsupported_frames += 1;
                        self.last_decode_error = Some(format!("{err}"));
                        self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                        return Err(err);
                    }
                }
            }
            None => None,
        };
        let mut evicted: [Option<Arc<RefFrame>>; 8] = [const { None }; 8];
        for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
            if header.refresh_frame_flags & (1 << slot) != 0
                && let Some(old) = reference.replace(Arc::clone(&entry))
            {
                evicted[slot] = Some(old);
            }
        }
        if let Ok(rf) = Arc::try_unwrap(entry) {
            self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
        }
        for old in evicted.into_iter().flatten() {
            if let Ok(rf) = Arc::try_unwrap(old) {
                self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
            }
        }
        let itut_t35 = if header.show_frame {
            core::mem::take(&mut self.parse.itut_t35)
        } else {
            Vec::new()
        };
        // dav1d `src/decode.c:3551`: görünmez kare (`show_frame = 0`) yalnız
        // `output_invisible_frames` ile çıktıdır (çıktı kopyası yukarıda).
        if let Some((mut frame, tools)) = cikti {
            if frame_pkt.timestamp.is_some() {
                frame.metadata_mut().timestamp = frame_pkt.timestamp;
            }
            let show = header.show_frame;
            let capi_meta = OutputCapiMeta {
                seq_hdr: self.parse.sequence_header_arc.clone(),
                frame_hdr: Some(Arc::new(header)),
                content_light: if show { self.parse.content_light } else { None },
                mastering_display: if show {
                    self.parse.mastering_display
                } else {
                    None
                },
                itut_t35,
                event_flags: frame_event_flags,
                packet_tag: frame_pkt.tag,
                new_temporal_unit,
                prealloc_id,
                is_show_existing: false,
                sira: 0,
            };
            self.outputs.push_back(OutputEntry::Frame(frame));
            self.outputs_pushed += 1;
            self.output_errors.push_back(None);
            self.output_tools.push_back(Some(tools));
            self.output_capi_meta.push_back(capi_meta);
        }
        Ok(())
    }

    /// `n_fc >= 2` (`Config::effective_frame_delay() > 1`) için kareler arası
    /// bağımlılık grafiği (`FrameSlot` vaatleri) ve gecikmeli Film Grain örtüşmeli
    /// boru hattı gönderimi (`ADR-0004` §2.3).
    fn decode_completed_pipeline(
        &mut self,
        header: FrameHeader,
        groups: Vec<TileGroupRaw>,
        seq: &SequenceHeader,
        frame_pkt: FramePacketInfo,
        prealloc: Option<&mut PreallocCb<'_>>,
    ) -> Result<()> {
        let n_fc = self.config.effective_frame_delay();
        if self.capi_strict_frame_delay {
            // C `dav1d` `out_delayed[0..n_fc]` halka tamponu semantiği: kareler erken
            // emekliye ayrılmaz, tam `n_fc` yuva dolunca en eski yuva (`Decode` veya
            // `ShowExisting`) sırayla emekliye ayrılır.
            while self.in_flight.len() >= n_fc {
                self.retire_front_in_flight(true)?;
            }
        } else {
            // 1. Zaten tamamlanmış ön uçuş görevlerini bloklamadan emekliye ayır (teslim). Bütçe
            //    muhasebesi buna bağlı değildir: yalnız `devir_ilerlet` olayında değişir.
            while self
                .in_flight
                .front()
                .is_some_and(InFlightEntry::is_done_nonblocking)
            {
                self.retire_front_in_flight(false)?;
            }
            // 2. Uçuş kuyruğundaki aktif çözme görevi sayısı `n_fc` sınırındaysa
            //    en eski uçuş karesini bekleyip emekliye ayır.
            //    D1 ayrıştırma kipine uygun ağır karelerde sınır `n_fc - 1` (tepe RSS; bkz.
            //    `Config::d1_ucus_siniri`).
            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            let d1_agir = crate::decode::intra::d1_agir_kare(
                groups.iter().map(|g| g.data.len()).sum(),
                (header.width[0] as usize).saturating_mul(header.height as usize),
                usize::from(header.tiling.cols) * usize::from(header.tiling.rows),
                self.config.effective_threads(),
            );
            #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
            let d1_agir = false;
            let ucus = self.config.d1_ucus_siniri(d1_agir);
            while self.in_flight.iter().filter(|e| e.is_decode()).count() >= ucus {
                self.retire_front_in_flight(true)?;
            }
        }
        self.devir_ilerlet(self.capi_strict_frame_delay)?;
        // 3. Erken doğrulama (`validate_frame_refs_slots`): hata durumunda yuvalar değişmez.
        //    Yarışlı ana-iş-parçacığı `is_failed_nonblocking()` kısa devresi yapılmaz;
        //    bağımlı kare işçi görevinde deterministik olarak hata verir (`dav1d` `decode.c:3452-3474`).
        let early = frame_format(seq).and_then(|(chroma, bd)| {
            validate_frame_refs_slots(&header, chroma, bd, &self.slot_promises)?;
            Ok((chroma, bd))
        });
        let (chroma, bd) = match early {
            Ok(pair) => pair,
            Err(err) => {
                self.parse
                    .header_state
                    .restore_slots(&self.parse.geri_al, header.refresh_frame_flags);
                self.unsupported_frames += 1;
                self.last_decode_error = Some(format!("{err}"));
                self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                return Err(err);
            }
        };

        let want_output = header.show_frame || self.config.output_invisible_frames;
        let need_capi_pic = want_output || header.refresh_frame_flags != 0;
        let prealloc_id = if need_capi_pic && let Some(cb) = prealloc {
            let is_alive =
                |id: u64| self.has_pending_prealloc_id(id) || self.has_ref_slot_prealloc_id(id);
            let req = PreallocRequest {
                width: header.width[1] as usize,
                height: header.height as usize,
                chroma,
                bit_depth: bd,
                seq_hdr: Some(seq),
                frame_hdr: &header,
                content_light: if header.show_frame {
                    self.parse.content_light
                } else {
                    None
                },
                mastering_display: if header.show_frame {
                    self.parse.mastering_display
                } else {
                    None
                },
                itut_t35: if header.show_frame {
                    &self.parse.itut_t35
                } else {
                    &[]
                },
                packet_tag: frame_pkt.tag,
                is_prealloc_id_alive: &is_alive,
            };
            match cb(&req) {
                Ok(id) => id,
                Err(err) => {
                    self.parse
                        .header_state
                        .restore_slots(&self.parse.geri_al, header.refresh_frame_flags);
                    self.unsupported_frames += 1;
                    self.last_decode_error = Some(format!("{err}"));
                    self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                    return Err(err);
                }
            }
        } else {
            0
        };

        // 5. Paylaşılan bütçe tabanını senkronla ve tile grup baytlarını ayır.
        //    `split_tile_groups` denetimi C `dav1d` (`src/decode.c:3191-3228`,
        //    `src/thread_task.c:802-814`) ile uyumlu olarak işçi görevine ertelenir;
        //    böylece `max_frame_delay > 1` kipinde bozuk `tile_size_minus_1` hatası
        //    senkron `send_packet`/`dav1d_send_data` yerine `receive_frame`/`dav1d_get_picture`
        //    aşamasında bildirilir.
        //    Bekleyen T.35 yükü (`parse.itut_t35`) yalnız `header.show_frame` iken aşağıda
        //    `mem::take` ile bu karenin `capi_meta` kaydına geçer ve kare uçuştayken
        //    `grup_tutucu` ile tutulur; bu yüzden tabandan çıkarılır, aksi halde aynı baytlar
        //    iki kez sayılırdı.
        let groups_bytes = tile_groups_bytes(&groups);
        let t35_bayti = if header.show_frame {
            itut_t35_vec_bytes(&self.parse.itut_t35)
        } else {
            0
        };
        let hdr_bayti = if want_output {
            core::mem::size_of::<FrameHeader>()
        } else {
            0
        };
        let grup_bayti = groups_bytes
            .saturating_add(t35_bayti)
            .saturating_add(hdr_bayti);
        self.pipeline_butce
            .taban_guncelle(self.kalici_bayt().saturating_sub(t35_bayti));
        let in_flight_butce = Butce::alt_defter(&self.pipeline_butce);
        if let Err(err) = in_flight_butce
            .ayir(grup_bayti)
            .and_then(|()| self.reserve_diagnostics_decoded_tools(&in_flight_butce))
            .and_then(|()| self.reserve_output_slot(&in_flight_butce, false, 0))
            .and_then(|()| {
                self.reserve_in_flight_slot(
                    &in_flight_butce,
                    core::mem::size_of::<InFlightDecodeTask>(),
                )
            })
        {
            self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
            drop(in_flight_butce);
            self.pipeline_butce.taban_guncelle(self.kalici_bayt());
            self.clear_slots_late_error(header.refresh_frame_flags);
            self.unsupported_frames += 1;
            self.last_decode_error = Some(format!("{err}"));
            self.last_error_packet_tag = Some(self.parse.current_packet_tag);
            return Err(err);
        }
        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
        let grup_tutucu = in_flight_butce.devret(grup_bayti);
        let pre_tutucu = in_flight_butce.devret(in_flight_butce.canli());
        drop(in_flight_butce);
        let kare_u = frame_format(seq).and_then(|(chroma, bd)| {
            self.kare_rezervasyonu(&header, chroma, bd, seq.sb128, groups_bytes, want_output)
        });
        if let Ok(u) = &kare_u {
            self.kare_u_max = self.kare_u_max.max(*u);
        }
        let kare_tutucu = match kare_u.and_then(|u| Butce::tut(&self.pipeline_butce, u)) {
            Ok(t) => t,
            Err(err) => {
                self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
                drop((grup_tutucu, pre_tutucu));
                self.pipeline_butce.taban_guncelle(self.kalici_bayt());
                self.clear_slots_late_error(header.refresh_frame_flags);
                self.unsupported_frames += 1;
                self.last_decode_error = Some(format!("{err}"));
                self.last_error_packet_tag = Some(self.parse.current_packet_tag);
                return Err(err);
            }
        };

        // 6. Yalnızca bu karenin gerçekte başvuracağı girdi referans yuvası vaatlerini
        //    yakala ve bu karenin yenilediği yuvalara yeni `Pending` `FrameSlot` vaadini yerleştir.
        let mut needed_slots: [Option<Arc<FrameSlot>>; 8] = [const { None }; 8];
        if matches!(header.frame_type, FrameType::Inter | FrameType::Switch) {
            for &ridx in &header.refidx {
                let slot = usize::from(ridx as u8);
                if slot < 8 && needed_slots[slot].is_none() {
                    needed_slots[slot] = self.slot_promises[slot].clone();
                }
            }
        }
        if header.primary_ref_frame != 7 {
            let pr = usize::from(header.primary_ref_frame);
            if pr < header.refidx.len() {
                let slot = usize::from(header.refidx[pr] as u8);
                if slot < 8 && needed_slots[slot].is_none() {
                    needed_slots[slot] = self.slot_promises[slot].clone();
                }
            }
        }
        let out_slot = FrameSlot::pending(
            header.width[1] as usize,
            header.height as usize,
            chroma,
            bd,
            prealloc_id,
        );
        let has_limit = self.config.allocation_limit.is_some();
        let task_id = NEXT_IN_FLIGHT_TASK_ID.fetch_add(1, Ordering::Relaxed);
        let mut girdi_kimlikleri: Vec<u64> = Vec::new();
        for (slot, vaat) in needed_slots.iter().enumerate() {
            if vaat.is_some()
                && self.golge_g[slot] != 0
                && !girdi_kimlikleri.contains(&self.golge_g[slot])
            {
                girdi_kimlikleri.push(self.golge_g[slot]);
            }
        }
        for slot in 0..8 {
            if header.refresh_frame_flags & (1 << slot) != 0 {
                self.golge_g[slot] = task_id;
                self.slot_promises.yaz(slot, Some(Arc::clone(&out_slot)));
                if let Some(old_rf) = self.pixel_refs[slot].take()
                    && let Ok(rf) = Arc::try_unwrap(old_rf)
                {
                    self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
                }
            }
        }

        let output_seq = if want_output {
            let s = self.outputs_pushed;
            self.outputs_pushed += 1;
            s
        } else {
            0
        };
        let frame_event_flags = self.parse.pending_event_flags;
        if want_output && header.spatial_id == self.parse.max_spatial_id {
            self.parse.pending_event_flags = 0;
        }
        let new_temporal_unit = core::mem::take(&mut self.parse.pending_new_temporal_unit);
        let itut_t35 = if header.show_frame {
            core::mem::take(&mut self.parse.itut_t35)
        } else {
            Vec::new()
        };
        let packet_tag = frame_pkt.tag;
        let packet_timestamp = frame_pkt.timestamp;
        let capi_meta_w = if want_output {
            let show = header.show_frame;
            Some(OutputCapiMeta {
                seq_hdr: self.parse.sequence_header_arc.clone(),
                frame_hdr: Some(Arc::new(header.clone())),
                content_light: if show { self.parse.content_light } else { None },
                mastering_display: if show {
                    self.parse.mastering_display
                } else {
                    None
                },
                itut_t35,
                event_flags: frame_event_flags,
                packet_tag,
                new_temporal_unit,
                prealloc_id,
                is_show_existing: false,
                sira: 0,
            })
        } else {
            None
        };

        let task = Arc::new(InFlightDecodeTask {
            task_id,
            refresh_frame_flags: header.refresh_frame_flags,
            packet_tag,
            prealloc_id,
            collect_tools: self.collect_diagnostics,
            out_slot: Arc::clone(&out_slot),
            input_refs: Mutex::new(InFlightInputRefs {
                slots: needed_slots,
                active: [const { None }; 8],
            }),
            started: AtomicBool::new(false),
            result: Mutex::new(None),
            done_cv: Condvar::new(),
        });
        self.in_flight
            .push_back(InFlightEntry::Decode(Arc::clone(&task)));
        self.cikti_hazirla();
        self.devir.push_back(DevirKaydi {
            sira: task.task_id,
            decode: true,
            tutucular: Vec::new(),
            cikti_bayt: 0,
            meta_bayt: 0,
            yenilenen: header.refresh_frame_flags,
            yeni_kimlik: task.task_id,
            girdiler: girdi_kimlikleri,
            basarisiz: false,
        });
        self.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
            self.kalici_bayt(),
            pre_tutucu.into_iter().collect(),
        );
        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());

        let task_worker = Arc::clone(&task);
        let seq_w = seq.clone();
        let seq_arc_w = self.parse.sequence_header_arc.clone();
        let hdr_w = header;
        let groups_w = groups;
        let dsp_w = self.dsp;
        let pool_w = self.pool.handle();
        let cancel_worker = Arc::clone(&self.cancel_flag);
        let apply_grain_flag = self.config.apply_grain;
        let has_allocation_limit = self.config.allocation_limit.is_some();
        let inloop_filters_w = self.inloop_filters;
        let strict_w = self.config.strict_std_compliance;

        self.pool.spawn_async(move || {
            task_worker.started.store(true, Ordering::Release);
            crate::decode::zaman::gorev_ayarla(task_worker.task_id);
            crate::decode::zaman::olay("basla", 0, u64::from(hdr_w.show_frame));
            let help_while_waiting = task_worker.out_slot.chroma == ChromaFormat::C444;
            struct TaskRefsCleanupGuard<'a> {
                task: &'a InFlightDecodeTask,
                pool: &'a WorkerPool,
                has_allocation_limit: bool,
            }
            impl TaskRefsCleanupGuard<'_> {
                fn clear(&self) {
                    let mut refs = self.task.input_refs.lock();
                    refs.slots.fill(None);
                    for r in &mut refs.active {
                        if let Some(rf) = r.take().and_then(|r| Arc::try_unwrap(r).ok()) {
                            self.pool
                                .buf_pool()
                                .recycle_ref_frame(rf, self.has_allocation_limit);
                        }
                    }
                }
            }
            impl Drop for TaskRefsCleanupGuard<'_> {
                fn drop(&mut self) {
                    self.clear();
                }
            }
            let cleanup_guard = TaskRefsCleanupGuard {
                task: &task_worker,
                pool: &pool_w,
                has_allocation_limit,
            };
            let body = || -> Result<CompletedFrame> {
                let mut tutucular = Vec::with_capacity(3);
                if let Some(gt) = grup_tutucu {
                    tutucular.push(gt);
                }
                if cancel_worker.load(Ordering::Acquire) {
                    return Err(Error::InvalidState("iptal edildi"));
                }
                let mut resolved_refs: [Option<Arc<RefFrame>>; 8] =
                    [None, None, None, None, None, None, None, None];
                // Henüz tamamlanmamış (ilerlemeli) referansların yuvaları: çözüm bitince nihai
                // durumları (Ready/Failed) beklenir. Referans sonradan hata verirse bu kare de hata
                // alır; böylece çıktı, referansın tamamlanmasını bekleyen klasik davranışla aynı ve
                // zamanlamadan bağımsız kalır (kısmi satırlardan başarılı görünen kare olmaz).
                let mut bekleyen_yuvalar: Vec<Arc<FrameSlot>> = Vec::new();
                let is_inter = matches!(hdr_w.frame_type, FrameType::Inter | FrameType::Switch);
                if is_inter {
                    for &ridx in &hdr_w.refidx {
                        let slot = usize::from(ridx as u8);
                        if resolved_refs[slot].is_none() {
                            let promise = task_worker.input_refs.lock().slots[slot].clone();
                            let Some(promise) = promise else {
                                return Err(Error::Unsupported(
                                    "referans çözülmedi: inter referans",
                                ));
                            };
                            let t0 = crate::decode::zaman::simdi();
                            let Some((rf, kesin)) =
                                promise.wait_early_with_help(&cancel_worker, &pool_w)
                            else {
                                return Err(Error::Unsupported(
                                    "referans çözülmedi: inter referans",
                                ));
                            };
                            crate::decode::zaman::bekleme("bekle_slot", rf.origin_task_id, 0, t0);
                            if !kesin {
                                bekleyen_yuvalar.push(Arc::clone(&promise));
                            }
                            let mut input_refs = task_worker.input_refs.lock();
                            input_refs.active[slot] = Some(Arc::clone(&rf));
                            input_refs.slots[slot] = None;
                            resolved_refs[slot] = Some(rf);
                        }
                    }
                }
                if hdr_w.primary_ref_frame != 7 {
                    let pr = usize::from(hdr_w.primary_ref_frame);
                    let slot = usize::from(hdr_w.refidx[pr] as u8);
                    if resolved_refs[slot].is_none() {
                        let promise = task_worker.input_refs.lock().slots[slot].clone();
                        let Some(promise) = promise else {
                            return Err(Error::Unsupported(
                                "referans çözülmedi: primary_ref_frame",
                            ));
                        };
                        let t0 = crate::decode::zaman::simdi();
                        let Some((rf, kesin)) =
                            promise.wait_early_with_help(&cancel_worker, &pool_w)
                        else {
                            return Err(Error::Unsupported(
                                "referans çözülmedi: primary_ref_frame",
                            ));
                        };
                        crate::decode::zaman::bekleme("bekle_slot", rf.origin_task_id, 1, t0);
                        if !kesin {
                            bekleyen_yuvalar.push(Arc::clone(&promise));
                        }
                        let mut input_refs = task_worker.input_refs.lock();
                        input_refs.active[slot] = Some(Arc::clone(&rf));
                        input_refs.slots[slot] = None;
                        resolved_refs[slot] = Some(rf);
                    }
                }
                if cancel_worker.load(Ordering::Acquire) {
                    return Err(Error::InvalidState("iptal edildi"));
                }

                let frame_butce = Butce::kare_defteri(kare_tutucu);
                let tiles = split_tile_groups(&groups_w, &hdr_w, &frame_butce)?;
                let mc_identity = seq_w.mtrx == 0;
                let decoded = decode_frame(
                    &seq_w,
                    &hdr_w,
                    &tiles,
                    &dsp_w,
                    &resolved_refs,
                    &frame_butce,
                    &pool_w,
                    inloop_filters_w,
                    strict_w,
                    false,
                    Some(&cancel_worker),
                    // İlerlemeli referans iskeleti: bütçe sınırı varken kapalı (klasik yayın).
                    (!has_allocation_limit).then(|| crate::decode::intra::ErkenIstegi {
                        slot: &task_worker.out_slot,
                        mc_identity,
                        capi_pic_id: prealloc_id,
                        event_flags: frame_event_flags,
                        seq_hdr: seq_arc_w.clone(),
                        origin_task_id: task_worker.task_id,
                    }),
                    true,
                )?;
                drop(tiles);
                drop(resolved_refs);
                for yuva in &bekleyen_yuvalar {
                    let t0 = crate::decode::zaman::simdi();
                    let tamam = yuva.wait(&cancel_worker);
                    crate::decode::zaman::bekleme(
                        "bekle_son",
                        tamam.as_ref().map_or(0, |r| r.origin_task_id),
                        0,
                        t0,
                    );
                    if tamam.is_none() {
                        return Err(Error::Unsupported("referans çözülmedi: inter referans"));
                    }
                }
                cleanup_guard.clear();
                let mut decoded = decoded;
                let decoded_tools = decoded.tools;

                // `4.A.1`: Referans olarak saklanmayan (`refresh_frame_flags == 0`) boru hattı
                // karelerinde `RefFrame` tutulmaz; `segmap`/`tmvs` anında havuza iade edilir
                // ve `decoded.pic` yerinde (`in-place`) çıktı `Frame`'ine dönüştürülür.
                if hdr_w.refresh_frame_flags == 0 {
                    let (pic, chroma, bd, segmap, tmvs) = (
                        decoded.pic,
                        decoded.chroma,
                        decoded.bd,
                        decoded.segmap,
                        decoded.tmvs,
                    );
                    pool_w
                        .buf_pool()
                        .recycle_segmap_tmvs(segmap, tmvs, has_allocation_limit);
                    let output = if let Some(capi_meta) = capi_meta_w {
                        let (_, frame_total) =
                            Frame::plane_byte_lens_and_total(pic.width, pic.height, chroma, bd)?;
                        let frame_tutucu = frame_butce.devret(frame_total);
                        let mut frame = Frame::from_owned_pic(
                            pic.width,
                            pic.height,
                            chroma,
                            bd,
                            pic.data,
                            pic.stride,
                            !has_allocation_limit,
                        )?;
                        let mut tools = decoded_tools;
                        if apply_grain_flag
                            && crate::decode::filmgrain::has_grain(&hdr_w.film_grain.data)
                        {
                            fill_fg_tools(&hdr_w.film_grain, &mut tools);
                            let fg_butce = &frame_butce;
                            let fg_pool = pool_w.single_thread_handle();
                            crate::dsp::profil_bd!(bd);
                            crate::decode::filmgrain::apply_grain_in_place(
                                &mut frame,
                                &hdr_w.film_grain.data,
                                mc_identity,
                                dsp_w.for_bit_depth(bd).fg(),
                                crate::decode::filmgrain::trace_picture(output_seq),
                                fg_butce,
                                &fg_pool,
                            )?;
                        }
                        if packet_timestamp.is_some() {
                            frame.metadata_mut().timestamp = packet_timestamp;
                        }
                        if let Some(t) = frame_tutucu {
                            tutucular.push(t);
                        }
                        // Son sahip bırakınca düzlemler havuza döner (M4-F2: kare başına
                        // 100 MB'lık tahsis/serbest bırakma ve sayfa hatası kalkar).
                        let frame = pool_output_frame(&pool_w, frame, has_allocation_limit);
                        Some((frame, tools, capi_meta))
                    } else {
                        pool_w.buf_pool().recycle_pic(pic, has_allocation_limit);
                        None
                    };
                    if let Some(t) = frame_butce.kare_bitir() {
                        tutucular.push(t);
                    }
                    return Ok(CompletedFrame {
                        ref_frame: None,
                        decoded_tools,
                        output,
                        _butce_tutucu: tutucular,
                    });
                }

                let decoded_bytes = decoded.bayt();
                let ref_tutucu = frame_butce.devret(decoded_bytes);

                let ref_frame = if let Some(rf) = decoded.early.take() {
                    // İskelet zaten yayınlandı ve tüm hücreleri tamamlandı; çalışma düzlemi boştur.
                    pool_w
                        .buf_pool()
                        .recycle_pic(decoded.pic, has_allocation_limit);
                    rf
                } else {
                    Arc::new(RefFrame::from_decoded(
                        decoded,
                        hdr_w.clone(),
                        mc_identity,
                        prealloc_id,
                        frame_event_flags,
                        seq_arc_w,
                        task_worker.task_id,
                    ))
                };

                if !has_allocation_limit {
                    ref_frame.pic.havuz_bagla(pool_w.buf_pool_weak());
                }

                // Gecikmeli Film Grain örtüşmesi (`dav1d` `DAV1D_TASK_TYPE_FG_APPLY`):
                // Loop Restoration biter bitmez grain'siz `RefFrame` anında `out_slot`'a
                // yayınlanır; bağımlı sonraki kare bu karenin `apply_grain` adımıyla
                // eşzamanlı olarak çözmeye başlar.
                if !has_allocation_limit {
                    task_worker.out_slot.publish_ready(Arc::clone(&ref_frame));
                    if help_while_waiting {
                        pool_w.notify_frame_progress();
                    }
                }

                if let Some(t) = ref_tutucu {
                    tutucular.push(t);
                }

                let output = if let Some(capi_meta) = capi_meta_w {
                    let out_butce = &frame_butce;
                    let mut tools = decoded_tools;
                    let output_pool = pipeline_output_pool(
                        &pool_w,
                        &ref_frame,
                        apply_grain_flag,
                        has_allocation_limit,
                    );
                    let mut frame = build_output_frame_from_ref(
                        apply_grain_flag,
                        &dsp_w,
                        &output_pool,
                        &ref_frame,
                        output_seq,
                        &mut tools,
                        out_butce,
                    )?;
                    if packet_timestamp.is_some() {
                        frame.metadata_mut().timestamp = packet_timestamp;
                    }
                    if let Some(t) = out_butce.devret(frame.allocation_bytes()) {
                        tutucular.push(t);
                    }
                    Some((frame, tools, capi_meta))
                } else {
                    None
                };

                if has_allocation_limit {
                    task_worker.out_slot.publish_ready(Arc::clone(&ref_frame));
                    if help_while_waiting {
                        pool_w.notify_frame_progress();
                    }
                }

                if let Some(t) = frame_butce.kare_bitir() {
                    tutucular.push(t);
                }
                Ok(CompletedFrame {
                    ref_frame: Some(ref_frame),
                    decoded_tools,
                    output,
                    _butce_tutucu: tutucular,
                })
            };
            #[cfg(feature = "std")]
            let run_res: Result<CompletedFrame> =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
                    Ok(res) => res,
                    Err(_) => Err(Error::InvalidState("asenkron kare çözme görevi panikledi")),
                };
            #[cfg(not(feature = "std"))]
            let run_res: Result<CompletedFrame> = body();

            crate::decode::zaman::olay("bitis", 0, u64::from(run_res.is_err()));
            // Emeklilik, sonuç yayınlandıktan sonra canlı girdi referansı görmemeli.
            drop(cleanup_guard);
            if run_res.is_err() {
                task_worker.out_slot.mark_failed();
            }
            {
                let mut guard = task_worker.result.lock();
                *guard = Some(run_res);
                task_worker.done_cv.notify_all();
            }
            if help_while_waiting {
                pool_w.notify_frame_progress();
            }
        });

        Ok(())
    }

    fn clear_slots_late_error(&mut self, refresh_frame_flags: u8) {
        self.parse.header_state.clear_slots(refresh_frame_flags);
        for slot in 0..8 {
            if refresh_frame_flags & (1 << slot) != 0 {
                self.pixel_refs[slot] = None;
                self.slot_promises.yaz(slot, None);
                self.golge_g[slot] = 0;
            }
        }
    }

    /// Uçuş kuyruğunun (`in_flight`) başındaki tek bir öğeyi emekliye ayırır.
    ///
    /// - `block == false`: başındaki görev henüz tamamlanmamışsa beklemez ve
    ///   `Ok(false)` döner.
    /// - `block == true`: başındaki görev tamamlanana kadar bekler (henüz
    ///   başlamamışsa kuyruktan çekip bizzat çalıştırır veya `active_batches`
    ///   alt-partilerine yardım eder) ve emekliye ayırıp `Ok(true)` döner.
    fn retire_front_in_flight(&mut self, block: bool) -> Result<bool> {
        let Some(front) = self.in_flight.front() else {
            return Ok(false);
        };
        if !block && !front.is_done_nonblocking() {
            return Ok(false);
        }
        let Some(entry) = self.in_flight.pop_front() else {
            return Ok(false);
        };
        match entry {
            InFlightEntry::ShowExisting {
                promise,
                output_seq,
                refresh_all_key,
                mut capi_meta,
                packet_timestamp,
                sira,
                rez,
            } => {
                while !promise.is_done_nonblocking() {
                    if let Some(work) = self.pool.try_pop_async_task() {
                        work();
                    } else if !self.pool.help_active_batch() {
                        break;
                    }
                }
                let Some(entry_rf) = promise.wait(&self.cancel_flag) else {
                    // `dav1d` (`src/obu.c:1594-1602`, `src/decode.c:3369-3377`, `src/lib.c:391-400`):
                    // `show_existing_frame` kendi çözme görevi üretmez (`retval == 0`); referans
                    // karesi `FRAME_ERROR` ile başarısız olduysa kare sessizce atılır ve yeni
                    // gelen paketler/süper-kare OBU'ları kesilmez.
                    // Muhasebe devir olayında (`devir_ilerlet`): rezervasyon kayıtta kalır.
                    self.devir_kaydet(sira, rez.into_iter().collect(), 0);
                    return Ok(true);
                };
                capi_meta.event_flags = entry_rf.event_flags;
                capi_meta.seq_hdr = entry_rf.seq_hdr.clone();
                let meta_has_hdr = capi_meta.frame_hdr.is_some();
                let hdr_bytes = if meta_has_hdr {
                    core::mem::size_of::<FrameHeader>()
                } else {
                    0
                };
                let meta_t35_bytes = itut_t35_vec_bytes(&capi_meta.itut_t35);
                let _ = (hdr_bytes, meta_t35_bytes);
                let out_butce = match rez {
                    Some(t) => Butce::kare_defteri(t),
                    None => Butce::alt_defter(&self.pipeline_butce),
                };
                let mut tools = ToolCounts::default();
                let output_pool = pipeline_output_pool(
                    &self.pool,
                    &entry_rf,
                    self.config.apply_grain,
                    out_butce.has_limit(),
                );
                let frame_res = self
                    .reserve_output_slot(&out_butce, false, 0)
                    .and_then(|()| {
                        build_output_frame_from_ref(
                            self.config.apply_grain,
                            &self.dsp,
                            &output_pool,
                            &entry_rf,
                            output_seq,
                            &mut tools,
                            &out_butce,
                        )
                    });
                self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
                let mut frame = match frame_res {
                    Ok(frame) => frame,
                    Err(err) => {
                        drop((entry_rf, promise));
                        let kalan = out_butce.kare_bitir();
                        self.devir_kaydet(sira, kalan.into_iter().collect(), 0);
                        if !self.capi_strict_frame_delay {
                            self.last_decode_error = Some(format!("{err}"));
                            self.last_error_packet_tag = Some(capi_meta.packet_tag);
                            drop(capi_meta);
                            return Err(err);
                        }
                        self.outputs.push_back(OutputEntry::DelayedError(err));
                        self.output_errors.push_back(None);
                        self.output_tools.push_back(None);
                        self.output_capi_meta.push_back(capi_meta);
                        return Ok(true);
                    }
                };
                if packet_timestamp.is_some() {
                    frame.metadata_mut().timestamp = packet_timestamp;
                }
                let mut out_tutucu: Vec<ButceTutucu> =
                    out_butce.devret(out_butce.canli()).into_iter().collect();
                out_tutucu.extend(out_butce.kare_bitir());
                if refresh_all_key {
                    for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                        if self.slot_promises[slot]
                            .as_ref()
                            .is_some_and(|p| Arc::ptr_eq(p, &promise))
                        {
                            *reference = Some(Arc::clone(&entry_rf));
                        }
                    }
                }
                drop((entry_rf, promise));
                let cikti_bayt = frame
                    .allocation_bytes()
                    .saturating_add(itut_t35_vec_bytes(&capi_meta.itut_t35))
                    .saturating_add(if capi_meta.frame_hdr.is_some() {
                        core::mem::size_of::<FrameHeader>()
                    } else {
                        0
                    });
                capi_meta.sira = sira;
                self.outputs.push_back(OutputEntry::Frame(frame));
                self.output_errors.push_back(None);
                self.output_tools.push_back(Some(tools));
                self.output_capi_meta.push_back(capi_meta);
                self.devir_kaydet(sira, out_tutucu, cikti_bayt);
                self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
                Ok(true)
            }
            InFlightEntry::Decode(task) => {
                // Görev henüz bir işçi tarafından başlatılmamışsa FIFO kuyruğundan
                // çekip doğrudan ana iş parçacığında çalıştır.
                while !task.started.load(Ordering::Acquire) && !task.is_done_nonblocking() {
                    if let Some(work) = self.pool.try_pop_async_task() {
                        work();
                    } else {
                        break;
                    }
                }
                if task.out_slot.chroma == ChromaFormat::C444 {
                    self.pool.help_batches_until(|| task.is_done_nonblocking());
                } else {
                    while !task.is_done_nonblocking() && self.pool.help_active_batch() {}
                }
                let res = {
                    let mut guard = task.result.lock();
                    while guard.is_none() {
                        guard = task.done_cv.wait(guard);
                    }
                    guard
                        .take()
                        .unwrap_or(Err(Error::InvalidState("uçuş görevi sonuç üretmedi")))
                };
                self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
                match res {
                    Ok(completed) => {
                        let has_limit = self.config.allocation_limit.is_some();
                        self.decoded_frames += 1;
                        self.last_tools = Some(completed.decoded_tools);
                        if self.collect_diagnostics && task.collect_tools {
                            self.decoded_tools.push(completed.decoded_tools);
                        }
                        let mut evicted: [Option<Arc<RefFrame>>; 8] = [const { None }; 8];
                        if let Some(rf_arc) = completed.ref_frame {
                            self.ref_bayt.insert(task.task_id, rf_arc.bayt());
                            let mut placed_any = false;
                            for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                                if task.refresh_frame_flags & (1 << slot) != 0
                                    && self.slot_promises[slot]
                                        .as_ref()
                                        .is_some_and(|p| Arc::ptr_eq(p, &task.out_slot))
                                {
                                    placed_any = true;
                                    if let Some(old) = reference.replace(Arc::clone(&rf_arc)) {
                                        evicted[slot] = Some(old);
                                    }
                                }
                            }
                            if !placed_any && Arc::strong_count(&task.out_slot) == 1 {
                                task.out_slot.clear_ready();
                            }
                            if let Ok(rf) = Arc::try_unwrap(rf_arc) {
                                self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
                            }
                        } else {
                            task.out_slot.clear_ready();
                        }
                        for old in evicted.into_iter().flatten() {
                            if let Ok(rf) = Arc::try_unwrap(old) {
                                self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
                            }
                        }
                        let mut cikti_bayt = 0usize;
                        if let Some((frame, tools, mut capi_meta)) = completed.output {
                            capi_meta.sira = task.task_id;
                            cikti_bayt = frame
                                .allocation_bytes()
                                .saturating_add(itut_t35_vec_bytes(&capi_meta.itut_t35))
                                .saturating_add(if capi_meta.frame_hdr.is_some() {
                                    core::mem::size_of::<FrameHeader>()
                                } else {
                                    0
                                });
                            self.outputs.push_back(OutputEntry::Frame(frame));
                            self.output_errors.push_back(None);
                            self.output_tools.push_back(Some(tools));
                            self.output_capi_meta.push_back(capi_meta);
                        }
                        let sira = task.task_id;
                        drop(task);
                        self.devir_kaydet(sira, completed._butce_tutucu, cikti_bayt);
                        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
                        Ok(true)
                    }
                    Err(err) => {
                        // `dav1d` (`src/decode.c:3362-3368, 3718-3720`): `n_fc > 1` arka plan
                        // çözme hatasında `c->refs[i]` başlık/vaat yuvaları silinmez (`out_slot`
                        // zaten `Failed` = `FRAME_ERROR` durumundadır) ve hata yeni karenin
                        // gönderimini kesmeden `outputs` kuyruğuna `DelayedError` olarak eklenir.
                        for (slot, reference) in self.pixel_refs.iter_mut().enumerate() {
                            if task.refresh_frame_flags & (1 << slot) != 0 {
                                *reference = None;
                            }
                        }
                        self.unsupported_frames += 1;
                        let hata_sira = task.task_id;
                        self.ref_bayt.insert(hata_sira, 0);
                        if let Some(k) = self.devir.iter_mut().find(|k| k.sira == hata_sira) {
                            k.basarisiz = true;
                        }
                        self.outputs.push_back(OutputEntry::DelayedError(err));
                        self.output_errors.push_back(None);
                        self.output_tools.push_back(None);
                        self.output_capi_meta.push_back(OutputCapiMeta {
                            packet_tag: task.packet_tag,
                            prealloc_id: task.prealloc_id,
                            ..OutputCapiMeta::default()
                        });
                        drop(task);
                        Ok(true)
                    }
                }
            }
        }
    }

    /// `reset()` ve `drop()` için uçuştaki tüm görevleri iptal edip temizce boşaltır.
    fn cancel_and_drain_in_flight(&mut self) {
        if self.in_flight.is_empty() {
            return;
        }
        self.cancel_flag.store(true, Ordering::Release);
        for promise in self.slot_promises.iter().flatten() {
            promise.mark_failed();
        }
        for entry in &self.in_flight {
            if let InFlightEntry::Decode(task) = entry {
                task.out_slot.mark_failed();
            }
        }
        self.pool.notify_frame_progress();
        while let Some(work) = self.pool.try_pop_async_task() {
            work();
        }
        while let Some(entry) = self.in_flight.pop_front() {
            if let InFlightEntry::Decode(task) = entry {
                let mut guard = task.result.lock();
                while guard.is_none() {
                    guard = task.done_cv.wait(guard);
                }
                let taken = guard.take();
                drop(guard);
                task.out_slot.clear_ready();
                drop(taken);
            }
        }
        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
        self.cancel_flag = Arc::new(AtomicBool::new(false));
    }

    /// `show_existing_frame` (dav1d `src/obu.c:1527-1641`).
    ///
    /// Yuva başlığı ya da resmi yoksa (ya da katı uyumda gösterilemiyorsa)
    /// hata döner ve başlık **bekler** (`dangling_show_existing`).
    fn show_existing(&mut self, slot: usize, opts: ParseOpts) -> Result<()> {
        if self.config.effective_frame_delay() > 1 && !self.parse_only {
            return self.show_existing_pipeline(slot, opts);
        }
        let fail = |what: &'static str| -> Result<()> {
            Err(BitstreamError::new(BitstreamErrorKind::InvalidFrameHeader(what), 0).into())
        };
        let Some(ref_hdr) = self.parse.header_state.reference(slot) else {
            return fail("show_existing_frame: referans yuva boş (obu.c 1529)");
        };
        if self.should_skip_show_existing(ref_hdr.frame_type) {
            self.parse.dangling_show_existing = None;
            return Ok(());
        }
        if !self.parse_only && self.pixel_refs.get(slot).and_then(Option::as_ref).is_none() {
            return fail("show_existing_frame: referans resmi yok (obu.c 1544)");
        }
        // dav1d `src/obu.c:1545-1548`: katı uyumda (`Config::strict_std_compliance`)
        // **gösterilemeyen** kareyi gösteren `show_existing` hata verir.
        // `showable` yuva durumudur; anahtar kare bir kez gösterilince 0'lanır
        // (`src/obu.c:1621`).
        if opts.strict && !self.parse.header_state.showable(slot) {
            return fail(
                "show_existing_frame: gösterilemeyen kare (strict_std_compliance; obu.c 1545-1548)",
            );
        }
        // P38: çıktı kopyası durum değişmeden **önce** ayrılır; bütçe ya da
        // ayırma hatasında başlık bekler (yukarıdaki hatalar gibi), yuvalar
        // değişmez.
        //
        // `show_existing` yeni blok çözmez ve C-ABI özel ayırıcısında yeni tahsis
        // yapmaz (`dav1d` `src/obu.c:1551, 1604` — referans yuvasının tamponunu
        // `capi_pic_id` üzerinden paylaşır).
        const PARSE_ONLY_MSG: &str = "yalnız ayrıştırma kipi";
        let mut parse_only_err: Option<String> = None;
        let cikti = if self.parse_only {
            let butce = self.butce_defteri(0);
            let res = self
                .reserve_diagnostics_frame_output(&butce)
                .and_then(|()| self.reserve_output_slot(&butce, false, PARSE_ONLY_MSG.len()));
            self.tepe_kat(&butce);
            res?;
            let mut err_msg = String::new();
            err_msg
                .try_reserve_exact(PARSE_ONLY_MSG.len())
                .map_err(|_| Error::AllocationFailed {
                    requested: PARSE_ONLY_MSG.len(),
                })?;
            err_msg.push_str(PARSE_ONLY_MSG);
            parse_only_err = Some(err_msg);
            None
        } else {
            let Some(entry) = self.pixel_refs.get(slot).and_then(Clone::clone) else {
                return fail("show_existing_frame: referans resmi yok (obu.c 1544)");
            };
            let mut tools = crate::decode::intra::ToolCounts::default();
            let butce = self.butce_defteri(0);
            let frame = build_output_frame_from_ref(
                self.config.apply_grain,
                &self.dsp,
                &self.pool,
                &entry,
                self.outputs_pushed,
                &mut tools,
                &butce,
            )
            .and_then(|frame| {
                self.reserve_diagnostics_frame_output(&butce)?;
                self.reserve_output_slot(&butce, true, 0)?;
                Ok(frame)
            });
            self.tepe_kat(&butce);
            Some((entry, frame?, tools))
        };
        self.parse.dangling_show_existing = None;
        let Some(displayed) = self.parse.header_state.show_existing(slot) else {
            return fail("show_existing_frame: referans yuva boş (obu.c 1529)");
        };
        // **Tuzak:** başlık çıktısı **gösterilen** karenin başlığıdır
        // (framehdr differential'ı bunu bekler); dav1d `show_existing`'i her
        // zaman `c->out`a verir (`src/obu.c:1550-1560`).
        if self.collect_diagnostics {
            self.frame_outputs.push(displayed.clone());
            self.frame_output_flags.push(true);
        }
        self.parse.frames_completed += 1;
        if self.parse_only {
            self.outputs
                .push_back(OutputEntry::Unsupported("yalnız ayrıştırma"));
            self.outputs_pushed += 1;
            self.output_errors.push_back(parse_only_err.take());
            self.output_tools.push_back(None);
            self.output_capi_meta.push_back(OutputCapiMeta::default());
            return Ok(());
        }
        let Some((entry, mut frame, tools)) = cikti else {
            return fail("show_existing_frame: referans resmi yok (obu.c 1544)");
        };
        if self.parse.current_packet_timestamp.is_some() {
            frame.metadata_mut().timestamp = self.parse.current_packet_timestamp;
        }
        // dav1d `src/obu.c:1619-1640`: gösterilen kare KEY ise diğer yedi yuva
        // da bu kareye yenilenir; piksel yuvaları başlık durumuyla
        // (`HeaderReferenceState::show_existing`) aynı kalmalıdır.
        if displayed.frame_type == FrameType::Key {
            for (i, reference) in self.pixel_refs.iter_mut().enumerate() {
                if i != slot {
                    *reference = Some(Arc::clone(&entry));
                    self.slot_promises.yaz_hazir(i, Arc::clone(&entry));
                }
            }
        }
        let frame_event_flags = entry.event_flags;
        let capi_meta = OutputCapiMeta {
            seq_hdr: entry.seq_hdr.clone(),
            frame_hdr: Some(Arc::new(displayed)),
            content_light: self.parse.content_light,
            mastering_display: self.parse.mastering_display,
            itut_t35: core::mem::take(&mut self.parse.itut_t35),
            event_flags: frame_event_flags,
            packet_tag: self.parse.current_packet_tag,
            new_temporal_unit: core::mem::take(&mut self.parse.pending_new_temporal_unit),
            prealloc_id: entry.capi_pic_id,
            is_show_existing: true,
            sira: 0,
        };
        self.outputs.push_back(OutputEntry::Frame(frame));
        self.outputs_pushed += 1;
        self.output_errors.push_back(None);
        self.output_tools.push_back(Some(tools));
        self.output_capi_meta.push_back(capi_meta);
        Ok(())
    }

    /// `n_fc >= 2` boru hattı için `show_existing_frame` işlemi.
    fn show_existing_pipeline(&mut self, slot: usize, opts: ParseOpts) -> Result<()> {
        let fail = |what: &'static str| -> Result<()> {
            Err(BitstreamError::new(BitstreamErrorKind::InvalidFrameHeader(what), 0).into())
        };
        let Some(ref_hdr) = self.parse.header_state.reference(slot) else {
            return fail("show_existing_frame: referans yuva boş (obu.c 1529)");
        };
        if self.should_skip_show_existing(ref_hdr.frame_type) {
            self.parse.dangling_show_existing = None;
            return Ok(());
        }
        if self
            .slot_promises
            .get(slot)
            .and_then(Option::as_ref)
            .is_none()
        {
            return fail("show_existing_frame: referans resmi yok (obu.c 1544)");
        }
        if opts.strict && !self.parse.header_state.showable(slot) {
            return fail(
                "show_existing_frame: gösterilemeyen kare (strict_std_compliance; obu.c 1545-1548)",
            );
        }
        let n_fc = self.config.effective_frame_delay();
        if self.capi_strict_frame_delay {
            while self.in_flight.len() >= n_fc {
                self.retire_front_in_flight(true)?;
            }
        } else {
            while self
                .in_flight
                .front()
                .is_some_and(InFlightEntry::is_done_nonblocking)
            {
                self.retire_front_in_flight(false)?;
            }
            while self.in_flight.len() >= n_fc {
                self.retire_front_in_flight(true)?;
            }
        }
        self.devir_ilerlet(true)?;
        let Some(promise) = self.slot_promises.get(slot).and_then(Clone::clone) else {
            return fail("show_existing_frame: referans resmi yok (obu.c 1544)");
        };
        let prealloc_id = promise.capi_pic_id();

        // Hem `allocation_limit == None` hem `allocation_limit == Some(_)` kiplerinde tek bir
        // FIFO `InFlightEntry::ShowExisting` yolu izlenir (`dav1d` `obu.c:1564-1607`).
        let t35_bayti = itut_t35_vec_bytes(&self.parse.itut_t35);
        self.pipeline_butce
            .taban_guncelle(self.kalici_bayt().saturating_sub(t35_bayti));
        let se_butce = Butce::alt_defter(&self.pipeline_butce);
        if let Err(err) = self
            .reserve_diagnostics_frame_output(&se_butce)
            .and_then(|()| {
                self.reserve_in_flight_slot(
                    &se_butce,
                    core::mem::size_of::<FrameHeader>().saturating_add(t35_bayti),
                )
            })
            .and_then(|()| self.reserve_output_slot(&se_butce, false, 0))
        {
            self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
            drop(se_butce);
            self.pipeline_butce.taban_guncelle(self.kalici_bayt());
            return Err(err);
        }
        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
        let pre_tutucu = se_butce.devret(se_butce.canli());
        drop(se_butce);

        let show_rez = Frame::plane_byte_lens_and_total(
            promise.width,
            promise.height,
            promise.chroma,
            promise.bd,
        )
        .map(|(_, toplam)| {
            let kat = if self.config.apply_grain { 2 } else { 1 };
            toplam.saturating_mul(kat).saturating_add(4096)
        })
        .and_then(|u| Butce::tut(&self.pipeline_butce, u));
        let show_rez = match show_rez {
            Ok(t) => t,
            Err(err) => {
                self.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
                    self.kalici_bayt(),
                    pre_tutucu.into_iter().collect(),
                );
                return Err(err);
            }
        };
        self.parse.dangling_show_existing = None;
        let Some(displayed) = self.parse.header_state.show_existing(slot) else {
            self.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
                self.kalici_bayt(),
                pre_tutucu.into_iter().collect(),
            );
            return fail("show_existing_frame: referans yuva boş (obu.c 1529)");
        };
        if self.collect_diagnostics {
            self.frame_outputs.push(displayed.clone());
            self.frame_output_flags.push(true);
        }
        self.parse.frames_completed += 1;
        let output_seq = self.outputs_pushed;
        self.outputs_pushed += 1;

        let refresh_all_key = displayed.frame_type == FrameType::Key;
        if refresh_all_key {
            let has_limit = self.config.allocation_limit.is_some();
            let kaynak_kimlik = self.golge_g[slot];
            for i in 0..8 {
                if i != slot {
                    self.golge_g[i] = kaynak_kimlik;
                    self.slot_promises.yaz(i, Some(Arc::clone(&promise)));
                    if let Some(old_rf) = self.pixel_refs[i].take()
                        && let Ok(rf) = Arc::try_unwrap(old_rf)
                    {
                        self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
                    }
                }
            }
        }
        let capi_meta = OutputCapiMeta {
            seq_hdr: None,
            frame_hdr: Some(Arc::new(displayed)),
            content_light: self.parse.content_light,
            mastering_display: self.parse.mastering_display,
            itut_t35: core::mem::take(&mut self.parse.itut_t35),
            event_flags: 0,
            packet_tag: self.parse.current_packet_tag,
            new_temporal_unit: core::mem::take(&mut self.parse.pending_new_temporal_unit),
            prealloc_id,
            is_show_existing: true,
            sira: 0,
        };
        let sira = NEXT_IN_FLIGHT_TASK_ID.fetch_add(1, Ordering::Relaxed);
        let meta_bayt = itut_t35_vec_bytes(&capi_meta.itut_t35)
            .saturating_add(core::mem::size_of::<FrameHeader>());
        let gosterilen = self.golge_g[slot];
        self.in_flight.push_back(InFlightEntry::ShowExisting {
            promise,
            output_seq,
            refresh_all_key,
            capi_meta,
            packet_timestamp: self.parse.current_packet_timestamp,
            sira,
            rez: Some(show_rez),
        });
        self.cikti_hazirla();
        self.devir.push_back(DevirKaydi {
            sira,
            decode: false,
            tutucular: Vec::new(),
            cikti_bayt: 0,
            meta_bayt,
            yenilenen: if refresh_all_key { 0xFF } else { 0 },
            yeni_kimlik: gosterilen,
            girdiler: if gosterilen != 0 {
                alloc::vec![gosterilen]
            } else {
                Vec::new()
            },
            basarisiz: false,
        });
        self.pipeline_butce.taban_guncelle_ve_tutuculari_birak(
            self.kalici_bayt(),
            pre_tutucu.into_iter().collect(),
        );
        self.allocation_peak = self.allocation_peak.max(self.pipeline_butce.tepe());
        if !self.capi_strict_frame_delay {
            while self
                .in_flight
                .front()
                .is_some_and(InFlightEntry::is_done_nonblocking)
            {
                self.retire_front_in_flight(false)?;
            }
        }
        Ok(())
    }

    /// Sıradaki çıktı karesini verir (`Ok(None)` = şu an çıktı yok; dav1d
    /// `dav1d_get_picture` `EAGAIN`).
    ///
    /// - [`DecoderState::Ready`] durumunda: emekliye ayrılmış `outputs` kuyruğunu
    ///   verir; ayrıca uçuş kuyruğunun (`in_flight`) başındaki görev zaten
    ///   tamamlanmışsa bloklamadan emekliye ayırıp verir; başındaki görev hâlâ
    ///   çalışıyorsa boru hattını tıkamamak için `Ok(None)` döner.
    /// - [`DecoderState::Draining`] (`flush()` sonrası) durumunda: uçuş
    ///   kuyruğunun başındaki görevi tamamlanana kadar bekleyip sırayla verir;
    ///   tüm uçuş kuyruğu ve `outputs` boşaldığında `Ok(None)` döner.
    ///
    /// # Hatalar
    ///
    /// [`Error::Unsupported`]: yalnız tanılama kipinde ([`Decoder::set_parse_only`])
    /// her kare için "yalnız ayrıştırma" girdisi veya uçuşta geç hata.
    pub fn receive_frame(&mut self) -> Result<Option<Frame>> {
        let block = self.state == DecoderState::Draining;
        Ok(self.receive_frame_capi(block)?.map(|(frame, _)| frame))
    }

    /// C-ABI (`dav1d_get_picture`) için sıradaki çıktı karesini ve eşlik eden
    /// C-ABI metaverisini döndürür (`block == true` ise uçuş kuyruğunun başını bekler).
    pub(crate) fn receive_frame_capi(
        &mut self,
        block: bool,
    ) -> Result<Option<(Frame, OutputCapiMeta)>> {
        loop {
            if let Some(entry) = self.outputs.pop_front() {
                let capi_meta = self.output_capi_meta.pop_front().unwrap_or_default();
                let out = match entry {
                    OutputEntry::Frame(frame) => {
                        let _ = self.output_errors.pop_front();
                        // Tanılama kuralı: sayaçlar **bu çıktı karesinin
                        // kendi** çözülen karesine bağlıdır; `show_existing` sıfır alır.
                        self.last_output_tools = self.output_tools.pop_front().flatten();
                        Ok(Some((frame, capi_meta)))
                    }
                    OutputEntry::Unsupported(reason) => {
                        if let Some(Some(detail)) = self.output_errors.pop_front() {
                            self.last_decode_error = Some(detail);
                        }
                        let _ = self.output_tools.pop_front();
                        self.last_output_tools = None;
                        self.last_error_packet_tag = Some(capi_meta.packet_tag);
                        Err(Error::Unsupported(reason))
                    }
                    OutputEntry::DelayedError(err) => {
                        let detail = self
                            .output_errors
                            .pop_front()
                            .flatten()
                            .unwrap_or_else(|| format!("{err}"));
                        self.last_decode_error = Some(detail);
                        let _ = self.output_tools.pop_front();
                        self.last_output_tools = None;
                        self.last_error_packet_tag = Some(capi_meta.packet_tag);
                        Err(err)
                    }
                };
                if self.config.effective_frame_delay() <= 1 {
                    self.sync_shared_kalici();
                }
                return out;
            }
            if !block && self.capi_strict_frame_delay && self.config.effective_frame_delay() > 1 {
                return Ok(None);
            }
            if !self.retire_front_in_flight(block)? {
                return Ok(None);
            }
        }
    }

    /// Son çözme hatasını üreten paketin C-ABI kimlik etiketi.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) const fn last_error_packet_tag(&self) -> Option<u64> {
        self.last_error_packet_tag
    }

    /// Verilen C-ABI paket etiketine (`packet_tag`) sahip bekleyen çıktı veya uçuş görevi var mı?
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn has_pending_packet_tag(&self, tag: u64) -> bool {
        if tag == 0 {
            return false;
        }
        (self.parse.header_state.current().is_some() && self.parse.first_tile_packet_tag == tag)
            || self.output_capi_meta.iter().any(|m| m.packet_tag == tag)
            || self.in_flight.iter().any(|e| match e {
                InFlightEntry::Decode(t) => t.packet_tag == tag,
                InFlightEntry::ShowExisting { capi_meta, .. } => capi_meta.packet_tag == tag,
            })
    }

    /// Verilen ön-tahsis kimliğine (`prealloc_id`) sahip bekleyen çıktı veya uçuş görevi var mı?
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn has_pending_prealloc_id(&self, id: u64) -> bool {
        if id == 0 {
            return false;
        }
        self.output_capi_meta.iter().any(|m| m.prealloc_id == id)
            || self.in_flight.iter().any(|e| match e {
                InFlightEntry::Decode(t) => {
                    if t.prealloc_id == id {
                        return true;
                    }
                    let inputs = t.input_refs.lock();
                    inputs
                        .active
                        .iter()
                        .flatten()
                        .any(|rf| rf.capi_pic_id == id)
                        || inputs
                            .slots
                            .iter()
                            .flatten()
                            .any(|s| s.has_live_capi_pic_id(id))
                }
                InFlightEntry::ShowExisting {
                    promise, capi_meta, ..
                } => capi_meta.prealloc_id == id || promise.capi_pic_id() == id,
            })
    }

    /// Verilen ön-tahsis kimliğine (`prealloc_id`) sahip canlı referans yuvası (`pixel_refs` veya `slot_promises`) var mı?
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn has_ref_slot_prealloc_id(&self, id: u64) -> bool {
        if id == 0 {
            return false;
        }
        self.pixel_refs
            .iter()
            .flatten()
            .any(|rf| rf.capi_pic_id == id)
            || self
                .slot_promises
                .iter()
                .flatten()
                .any(|slot| slot.has_live_capi_pic_id(id))
    }

    /// C-ABI (`dav1d_apply_grain`) için bütçe sınırı altında kaynak `Frame` ayırır.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn alloc_capi_frame(
        &self,
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
    ) -> Result<Frame> {
        let butce = self.butce_defteri(0);
        Frame::new_in(width, height, chroma, bd, &butce)
    }

    /// C resim tamponuna kopyalanan 8K 4:2:0 çıktının Rust düzlemlerini havuza döndürür.
    #[cfg(feature = "std")]
    pub(crate) fn recycle_capi_frame(&self, frame: Frame) {
        let pixels = frame.width().saturating_mul(frame.height());
        if self.config.allocation_limit.is_some()
            || frame.chroma_format() != ChromaFormat::C420
            || !(7680 * 4320..=8192 * 4320).contains(&pixels)
        {
            return;
        }
        let pool = self.pool.buf_pool();
        for data in frame.into_plane_data() {
            pool.put_u8_vec(data, false);
        }
    }

    /// C-ABI (`dav1d_apply_grain`) için verilen kareye film grain uygular.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn apply_grain_capi(
        &self,
        frame: &mut Frame,
        fg: &crate::bitstream::frame_header::FilmGrainHeader,
        mc_identity: bool,
    ) -> Result<()> {
        use crate::decode::filmgrain;

        let butce = self.butce_defteri(frame.allocation_bytes());
        let bd = frame.bit_depth();
        crate::dsp::profil_bd!(bd);
        filmgrain::apply_grain_in_place(
            frame,
            &fg.data,
            mc_identity,
            self.dsp.for_bit_depth(bd).fg(),
            filmgrain::trace_picture(self.outputs_pushed),
            &butce,
            &self.pool,
        )
    }

    /// Çıktı sırasıyla biriken kare başlıklarını **boşaltır** (yalnızca
    /// [`Decoder::set_collect_diagnostics`]`(true)` etkinken doldurulur;
    /// varsayılan olarak boş döner).
    ///
    /// Sıra dav1d `dav1d_get_picture` sırasıyla aynıdır: tek iş parçacıklı
    /// çözücüde kodlama sırası; `show_existing_frame` durumunda **gösterilen
    /// referans karenin** başlığı (dav1d `src/obu.c` 1581–1641). Görünmez
    /// kareler de (`show_frame = 0`) kare tamamlandığında buraya eklenir;
    /// dav1d oracle'ı `output_invisible_frames = 1` ile aynı davranışı üretir.
    #[must_use]
    pub fn drain_frame_headers(&mut self) -> Vec<FrameHeader> {
        core::mem::take(&mut self.frame_outputs)
    }

    /// `drain_frame_headers()` ile **hizalı** gösterim bayrakları (yalnızca
    /// [`Decoder::set_collect_diagnostics`]`(true)` etkinken doldurulur).
    ///
    /// `true` ise çıktı karesi `show_frame`/`show_existing_frame` ile
    /// gösterilir (dav1d varsayılan çıktı kümesi).
    pub fn drain_frame_output_flags(&mut self) -> Vec<bool> {
        core::mem::take(&mut self.frame_output_flags)
    }

    /// Bekleyen çıktı kare başlığı sayısı (yalnızca
    /// [`Decoder::set_collect_diagnostics`]`(true)` etkinken büyür).
    #[must_use]
    pub fn pending_frame_headers(&self) -> usize {
        self.frame_outputs.len()
    }

    /// Bekleyen (tile'ları henüz tamamlanmamış) kare başlığı.
    #[must_use]
    pub fn pending_frame_header(&self) -> Option<&FrameHeader> {
        self.parse.header_state.current()
    }

    /// Referans yuvasındaki kare başlığı (0–7).
    #[must_use]
    pub fn reference_header(&self, slot: usize) -> Option<&FrameHeader> {
        self.parse.header_state.reference(slot)
    }

    /// Bekleyen karenin şimdiye kadar aldığı tile sayısı.
    #[must_use]
    pub fn pending_tile_count(&self) -> usize {
        self.parse.header_state.n_tiles()
    }

    /// Ayrıştırılan frame header sayısı (redundant dâhil).
    #[must_use]
    pub const fn frame_header_parses(&self) -> u64 {
        self.parse.frame_header_parses
    }

    /// Tamamlanan (bütün tile'ları gelen) kare sayısı; `show_existing_frame`
    /// gösterimleri dâhil.
    #[must_use]
    pub const fn frames_completed(&self) -> u64 {
        self.parse.frames_completed
    }

    /// İşlenen tile group OBU sayısı.
    #[must_use]
    pub const fn tile_groups_processed(&self) -> u64 {
        self.parse.tile_groups_processed
    }

    /// Sınırlarıyla atlanan tile verisi (bayt).
    #[must_use]
    pub const fn tile_bytes_skipped(&self) -> u64 {
        self.parse.tile_bytes_skipped
    }

    /// Son tile group'un başlangıç/bitiş ve tile boyutları.
    #[must_use]
    pub fn last_tile_group(&self) -> Option<&TileGroupInfo> {
        self.parse.last_tile_group.as_ref()
    }

    /// Bekleyen paketlerin işlenmesini ve karelerin teslimini ister.
    ///
    /// Durumu [`DecoderState::Draining`] yapar ve **idempotenttir**: arka arkaya
    /// çağrılabilir. Bu durumda `send_packet` [`Error::InvalidState`] döner.
    pub fn flush(&mut self) {
        self.state = DecoderState::Draining;
    }

    /// Kareler arası havuzda tutulan kare düzlemi baytı.
    #[cfg(all(test, feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn havuz_duzlem_bayti(&self) -> usize {
        self.pool.buf_pool().duzlem_bayti()
    }

    /// Çözücüyü yeni bir akışa hazırlar (dav1d `dav1d_flush`,
    /// `src/lib.c:526-557`).
    ///
    /// Durum [`DecoderState::Ready`]; etkin sequence header, bekleyen kare,
    /// referans yuvaları (başlık + piksel + CDF + segment haritası), çıktı
    /// kuyruğu ve sayaçlar **sıfırlanır** (GUV-01: bozuk akış sonrası tanımlı
    /// kurtarma noktası). Yapılandırma, CPU/DSP seçimi ve dav1d gibi seçili
    /// operating point maskesi (`operating_point_idc`, `max_spatial_id`;
    /// bir sonraki dizi başlığına kadar katman süzgeci) **korunur**.
    pub fn reset(&mut self) {
        self.allocation_peak = self.allocation_peak();
        self.cancel_and_drain_in_flight();
        self.allocation_peak = self.allocation_peak();
        self.state = DecoderState::Ready;
        self.parse = ParseState {
            operating_point_idc: self.parse.operating_point_idc,
            max_spatial_id: self.parse.max_spatial_id,
            ..ParseState::default()
        };
        self.frame_outputs = Vec::new();
        self.frame_output_flags = Vec::new();
        self.outputs = VecDeque::new();
        self.cikti_log.clear();
        self.devir.clear();
        self.devir_siniri = 0;
        self.golge_g = [0; 8];
        self.golge_d = [0; 8];
        self.ref_bayt.clear();
        self.output_errors = VecDeque::new();
        self.output_tools = VecDeque::new();
        self.output_capi_meta = VecDeque::new();
        self.in_flight = VecDeque::new();
        self.last_error_packet_tag = None;
        self.last_output_tools = None;
        self.slot_promises = Vaatler::bos();
        // dav1d `dav1d_flush` gibi tampon havuzu korunur: referans karelerin
        // düzlemleri havuza döner, sonraki akış (aynı boyutta) yeniden
        // sıfırlanmış tahsis yapmaz. Dizi başlığı değişince havuzda yalnız
        // kare düzlemleri (sınırlı toplam boyla) kalır.
        let has_limit = self.config.allocation_limit.is_some();
        for slot in &mut self.pixel_refs {
            if let Some(rf) = slot.take()
                && let Ok(rf) = Arc::try_unwrap(rf)
            {
                self.pool.buf_pool().recycle_ref_frame(rf, has_limit);
            }
        }
        self.pipeline_butce = match self.shared_butce {
            Some(ref ust) => Arc::new(Butce::alt_defter(ust)),
            None => Arc::new(Butce::yeni(self.config.allocation_limit, 0)),
        };
        self.decoded_frames = 0;
        self.unsupported_frames = 0;
        self.last_decode_error = None;
        self.outputs_pushed = 0;
        // P38: kare başına büyüyen tanılama listesi de sıfırlanır (bütçe
        // defterinin tabanında sayılır; `decoded_frames` ile hizalı).
        self.decoded_tools = Vec::new();
    }

    /// Son çözülen karenin araç kapsamı sayaçları (tanılama).
    ///
    /// Sayaçlar üretim API'sinin **anlamını değiştirmez**; yalnız gözlem
    /// sağlar ve bağımlılık eklemez (tanılama sayacı).
    #[must_use]
    pub fn last_tool_counts(&self) -> Option<&crate::decode::intra::ToolCounts> {
        self.last_output_tools.as_ref()
    }

    /// Çözülen **her** karenin araç sayaçları (çözüm sırasıyla; yalnızca
    /// [`Decoder::set_collect_diagnostics`]`(true)` etkinken doldurulur).
    #[must_use]
    pub fn decoded_tool_counts(&self) -> &[crate::decode::intra::ToolCounts] {
        &self.decoded_tools
    }

    /// Son çözüm hatası (tanılama).
    #[must_use]
    pub fn last_decode_error(&self) -> Option<&str> {
        self.last_decode_error.as_deref()
    }

    /// Başarıyla çözülen kare sayısı.
    #[must_use]
    pub const fn decoded_frames(&self) -> u64 {
        self.decoded_frames
    }

    /// Kapsam dışı olduğu için çözülemeyen çıktı kare sayısı.
    #[must_use]
    pub const fn unsupported_frames(&self) -> u64 {
        self.unsupported_frames
    }

    /// Geçerli durum.
    #[must_use]
    pub const fn state(&self) -> DecoderState {
        self.state
    }

    /// Etkin (son başarıyla ayrıştırılan) sequence header.
    #[must_use]
    pub fn sequence_header(&self) -> Option<&SequenceHeader> {
        self.parse.sequence_header.as_ref()
    }

    /// Seçili operating point'in `operating_point_idc` maskesi (12 bit).
    #[must_use]
    pub const fn operating_point_idc(&self) -> u16 {
        self.parse.operating_point_idc
    }

    /// Seçili operating point'in en büyük spatial katman kimliği.
    #[must_use]
    pub const fn max_spatial_id(&self) -> u8 {
        self.parse.max_spatial_id
    }

    /// Başarıyla uygulanan sequence header sayısı.
    #[must_use]
    pub const fn sequence_header_updates(&self) -> u64 {
        self.parse.sequence_header_updates
    }

    /// Operating point katman süzgeciyle atlanan OBU sayısı.
    #[must_use]
    pub const fn layer_obus_skipped(&self) -> u64 {
        self.parse.layer_obus_skipped
    }

    /// Kurulumda kullanılan yapılandırma.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Etkin CPU bayrakları (kullanıcı maskesi düşülmüş hâli).
    #[must_use]
    pub const fn cpu_flags(&self) -> CpuFlags {
        self.cpu_flags
    }

    /// Kurulumda **bir kez** seçilen DSP tablosu (değişmez).
    #[must_use]
    pub const fn dsp(&self) -> &DspDispatch {
        &self.dsp
    }
    /// Metadata OBU ayrıştırma ve denetimi (`dav1d` `src/obu.c:1356-1515`):
    /// `metadata_type` leb128 hatası; HDR CLL (32 bit), HDR MDCV (192 bit) ve
    /// ITU-T T.35 yüklerini ayrıştırıp saklar.
    fn process_metadata_obu(&mut self, obu: &Obu<'_>, strict: bool) -> Result<()> {
        let base = obu.payload_offset_bits();
        let mut reader = BitReader::new(obu.payload);
        let meta_type = reader
            .read_uleb128()
            .map_err(|err| rebase_payload_error(err, base))?;
        match meta_type {
            1 => {
                // OBU_META_HDR_CLL (32 bit)
                let max_cll = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?
                    as u16;
                let max_fall = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?
                    as u16;
                reader
                    .read_trailing_bits(strict)
                    .map_err(|err| rebase_payload_error(err, base))?;
                self.parse.content_light = Some((max_cll, max_fall));
                Ok(())
            }
            2 => {
                // OBU_META_HDR_MDCV (192 bit)
                let mut primaries = [[0u16; 2]; 3];
                for p in &mut primaries {
                    p[0] = reader
                        .read_bits(16)
                        .map_err(|err| rebase_payload_error(err, base))?
                        as u16;
                    p[1] = reader
                        .read_bits(16)
                        .map_err(|err| rebase_payload_error(err, base))?
                        as u16;
                }
                let wp0 = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?
                    as u16;
                let wp1 = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?
                    as u16;
                let max_hi = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?;
                let max_lo = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?;
                let min_hi = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?;
                let min_lo = reader
                    .read_bits(16)
                    .map_err(|err| rebase_payload_error(err, base))?;
                reader
                    .read_trailing_bits(strict)
                    .map_err(|err| rebase_payload_error(err, base))?;
                self.parse.mastering_display = Some(MasteringDisplayMeta {
                    primaries,
                    white_point: [wp0, wp1],
                    max_luminance: (max_hi << 16) | max_lo,
                    min_luminance: (min_hi << 16) | min_lo,
                });
                Ok(())
            }
            4 => {
                // OBU_META_ITUT_T35 (`src/obu.c:1455-1520`, `e5fd231fe9`)
                let start = reader.byte_position();
                let mut valid = false;
                if let Some(rest) = obu.payload.get(start..)
                    && let Some(end) = itut_t35_payload_end(rest)
                    && end > 0
                {
                    let country_code = rest[0];
                    if country_code != 0xFF || end >= 2 {
                        let (ext, payload_start) = if country_code == 0xFF {
                            (rest[1], 2usize)
                        } else {
                            (0u8, 1usize)
                        };
                        if payload_start < end {
                            valid = true;
                            // `dav1d` `src/obu.c:1475`: `(c->n_itut_t35 + 1) > INT_MAX / sizeof(*c->itut_t35)`
                            const MAX_ITUT_T35_ENTRIES: usize = (i32::MAX as usize) / 24;
                            if self.parse.itut_t35.len() >= MAX_ITUT_T35_ENTRIES {
                                return Err(payload_error(
                                    obu,
                                    BitstreamErrorKind::InvalidFrameHeader(
                                        "ITU-T T.35 girdi sayısı üst sınırı aşıldı (obu.c 1475)",
                                    ),
                                ));
                            }
                            let old_cap = self.parse.itut_t35.capacity();
                            let grow_entries = if self.parse.itut_t35.len() == old_cap {
                                old_cap.max(4)
                            } else {
                                0
                            };
                            let grow_bytes = grow_entries
                                .checked_mul(core::mem::size_of::<ItutT35Meta>())
                                .ok_or(Error::SizeOverflow {
                                    stage: crate::error::SizeStage::TotalAllocation,
                                    lhs: grow_entries,
                                    rhs: core::mem::size_of::<ItutT35Meta>(),
                                })?;
                            let butce = self.butce_defteri(0);
                            let res = butce
                                .ayir(grow_bytes)
                                .and_then(|()| butce.kopya(&rest[payload_start..end]));
                            self.tepe_kat(&butce);
                            let payload = res?;
                            if self.parse.itut_t35.len() == old_cap {
                                self.parse
                                    .itut_t35
                                    .try_reserve_exact(grow_entries)
                                    .map_err(|_| Error::AllocationFailed {
                                        requested: old_cap
                                            .saturating_add(grow_entries)
                                            .saturating_mul(core::mem::size_of::<ItutT35Meta>()),
                                    })?;
                            }
                            self.parse.itut_t35.push(ItutT35Meta {
                                country_code,
                                country_code_extension_byte: ext,
                                payload,
                            });
                        }
                    }
                }
                if !valid && self.capi_log_enabled && self.parse.capi_warnings.len() < 64 {
                    self.parse
                        .capi_warnings
                        .push("Malformed ITU-T T.35 metadata message format".into());
                }
                Ok(())
            }
            3 | 5 => Ok(()),
            _ => {
                if meta_type > 31 && self.capi_log_enabled && self.parse.capi_warnings.len() < 64 {
                    self.parse
                        .capi_warnings
                        .push(format!("Unknown Metadata OBU type {meta_type}"));
                }
                Ok(())
            }
        }
    }

    /// Son `frame_size_limit` aşımında yakalanan `(width, height, limit)` üçlüsünü alır.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn take_last_frame_size_limit_exceeded(&mut self) -> Option<(i32, i32, u64)> {
        self.parse.last_frame_size_limit_exceeded.take()
    }

    /// Biriken ölümcül olmayan C-ABI OBU uyarı iletilerini (`Dav1dLogger`) alır ve temizler.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn take_capi_warnings(&mut self) -> Vec<String> {
        core::mem::take(&mut self.parse.capi_warnings)
    }
}

fn itut_t35_payload_end(rest: &[u8]) -> Option<usize> {
    let last = *rest.last()?;
    if last != 0 {
        return (last == 0x80).then_some(rest.len() - 1);
    }

    // Sondaki sıfır dolgusunu atla. Son sıfır olmayan bayt 0x80 olmalı.
    const BLOCK_BYTES: usize = 32;
    let (offset, tail) = if rest.len() < BLOCK_BYTES {
        (0, rest)
    } else {
        let (block_offset, block) = last_nonzero_chunk::<BLOCK_BYTES>(rest);
        let (word_offset, tail) = last_nonzero_chunk::<8>(block);
        (block_offset + word_offset, tail)
    };
    let end = tail.iter().rposition(|&byte| byte != 0)?;
    (tail[end] == 0x80).then_some(offset + end)
}

fn last_nonzero_chunk<const N: usize>(bytes: &[u8]) -> (usize, &[u8]) {
    let (prefix, chunks) = bytes.as_rchunks::<N>();
    match chunks.iter().rposition(|chunk| *chunk != [0; N]) {
        Some(index) => (prefix.len() + index * N, chunks[index].as_slice()),
        None => (0, prefix),
    }
}

fn itut_t35_vec_bytes(items: &Vec<ItutT35Meta>) -> usize {
    let mut bytes = items
        .capacity()
        .saturating_mul(core::mem::size_of::<ItutT35Meta>());
    for item in items {
        bytes = bytes.saturating_add(item.payload.capacity());
    }
    bytes
}

fn tile_groups_bytes(groups: &Vec<TileGroupRaw>) -> usize {
    let mut bytes = groups
        .capacity()
        .saturating_mul(core::mem::size_of::<TileGroupRaw>());
    for group in groups {
        bytes = bytes.saturating_add(group.data.capacity());
    }
    bytes
}

/// `n_fc >= 2` boru hattı için referans yuvası vaatlerini (`FrameSlot`) başlık
/// düzeyinde doğrular (`dav1d` `decode.c:3446-3478`).
fn validate_frame_refs_slots(
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    bd: BitDepth,
    slots: &[Option<Arc<FrameSlot>>; 8],
) -> Result<()> {
    let is_inter = matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch);
    if is_inter {
        for i in 0..7 {
            let slot = usize::from(hdr.refidx[i] as u8);
            let Some(r) = slots.get(slot).and_then(Option::as_ref) else {
                return Err(Error::Unsupported("referans çözülmedi: inter referans"));
            };
            let cur_w = hdr.width[0] as usize;
            let cur_h = hdr.height as usize;
            if cur_w * 2 < r.width
                || cur_h * 2 < r.height
                || cur_w > r.width * 16
                || cur_h > r.height * 16
            {
                return Err(Error::InvalidData("ölçekli referans oranı aralık dışında"));
            }
            if r.chroma != chroma || r.bd != bd {
                return Err(Error::InvalidData("referans piksel biçimi uyuşmuyor"));
            }
        }
        if hdr.primary_ref_frame != 7 {
            let pr = usize::from(hdr.primary_ref_frame);
            let slot = usize::from(hdr.refidx[pr] as u8);
            let Some(_) = slots.get(slot).and_then(Option::as_ref) else {
                return Err(Error::Unsupported("referans çözülmedi: primary_ref_frame"));
            };
        }
    }
    Ok(())
}

fn fill_fg_tools(fg: &crate::bitstream::frame_header::FilmGrainHeader, tools: &mut ToolCounts) {
    let d = &fg.data;
    tools.fg_applied = 1;
    tools.fg_update0 = u64::from(!fg.update);
    tools.fg_overlap = u64::from(d.overlap_flag);
    tools.fg_csfl = u64::from(d.chroma_scaling_from_luma);
    tools.fg_clip = u64::from(d.clip_to_restricted_range);
    tools.fg_ar_lag1 = u64::try_from(d.ar_coeff_lag).unwrap_or(0) + 1;
    tools.fg_y = u64::from(d.num_y_points != 0);
    tools.fg_uv = u64::from(d.num_uv_points[0] != 0 || d.num_uv_points[1] != 0);
}

/// Referans olarak saklanmayan (`refresh_frame_flags == 0`) karelerde `PicBuf`'u
/// yerinde [`Frame`]'e sıkıştırır ve varsa şerit bazlı Film Grain uygular (`4.A.1`).
#[allow(clippy::too_many_arguments)]
fn build_output_frame_in_place(
    apply_grain_cfg: bool,
    dsp: &DspDispatch,
    pool: &WorkerPool,
    pic: crate::decode::intra::PicBuf,
    chroma: ChromaFormat,
    bd: BitDepth,
    fg: &crate::bitstream::frame_header::FilmGrainHeader,
    mc_identity: bool,
    output_seq: u64,
    tools: &mut ToolCounts,
    butce: &Butce,
    grain_prep: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
) -> Result<Frame> {
    use crate::decode::filmgrain;
    let (_, total) = Frame::plane_byte_lens_and_total(pic.width, pic.height, chroma, bd)?;
    butce.ayir(total)?;
    let mut frame = Frame::from_owned_pic(
        pic.width,
        pic.height,
        chroma,
        bd,
        pic.data,
        pic.stride,
        !butce.has_limit(),
    )
    .inspect_err(|_| butce.birak(total))?;
    let d = &fg.data;
    if !apply_grain_cfg || !filmgrain::has_grain(d) {
        return Ok(pool_output_frame(pool, frame, butce.has_limit()));
    }
    fill_fg_tools(fg, tools);
    crate::dsp::profil_bd!(bd);
    filmgrain::apply_grain_in_place_onceden(
        &mut frame,
        d,
        mc_identity,
        dsp.for_bit_depth(bd).fg(),
        filmgrain::trace_picture(output_seq),
        butce,
        pool,
        grain_prep,
    )
    .inspect_err(|_| butce.birak(total))?;
    Ok(pool_output_frame(pool, frame, butce.has_limit()))
}

/// Referans olarak saklanacak (`refresh_frame_flags != 0`, `n_fc == 1`) karenin
/// `&mut PicBuf` düzlemlerinden tek geçişte çıktı [`Frame`]'ini üretir (`4.A.1`).
#[allow(clippy::too_many_arguments)]
fn build_output_frame_from_mut_pic(
    apply_grain_cfg: bool,
    dsp: &DspDispatch,
    pool: &WorkerPool,
    pic: &mut crate::decode::intra::PicBuf,
    chroma: ChromaFormat,
    bd: BitDepth,
    fg: &crate::bitstream::frame_header::FilmGrainHeader,
    mc_identity: bool,
    output_seq: u64,
    tools: &mut ToolCounts,
    butce: &Butce,
    grain_prep: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
) -> Result<Frame> {
    use crate::decode::filmgrain;
    let (lens, _) = Frame::plane_byte_lens_and_total(pic.width, pic.height, chroma, bd)?;
    let bufs = pool.buf_pool().take_u8_triple(lens, butce.has_limit());
    let d = &fg.data;
    if !apply_grain_cfg || !filmgrain::has_grain(d) {
        return Frame::new_from_pic_in(
            pic.width,
            pic.height,
            chroma,
            bd,
            &mut pic.data,
            pic.stride,
            bufs,
            butce,
            pool,
        );
    }
    fill_fg_tools(fg, tools);
    crate::dsp::profil_bd!(bd);
    filmgrain::apply_grain_from_pic_mut(
        pic,
        chroma,
        bd,
        d,
        mc_identity,
        dsp.for_bit_depth(bd).fg(),
        filmgrain::trace_picture(output_seq),
        bufs,
        butce,
        pool,
        grain_prep,
    )
    .map(|frame| pool_output_frame(pool, frame, butce.has_limit()))
}

/// Büyük işçi havuzlarında 4:4:4 düzlem kopyasını kare içi işçilere dağıtır.
fn pipeline_output_pool(
    pool: &WorkerPool,
    rf: &RefFrame,
    apply_grain_cfg: bool,
    has_allocation_limit: bool,
) -> WorkerPool {
    if pool.n_threads() >= 8
        && rf.chroma == ChromaFormat::C444
        && !has_allocation_limit
        && (!apply_grain_cfg || !crate::decode::filmgrain::has_grain(&rf.hdr.film_grain.data))
    {
        pool.handle()
    } else {
        pool.single_thread_handle()
    }
}

/// Çıktı karesinin paylaştığı referans karesi. Son paylaşan bıraktığında
/// kare başka yerde tutulmuyorsa düzlem tamponları havuza döner.
struct SharedRefPlanes {
    rf: Option<Arc<RefFrame>>,
    pool: alloc::sync::Weak<crate::decode::intra::DecodeBufPool>,
}

impl crate::frame::SharedPlanes for SharedRefPlanes {
    #[inline]
    fn plane_bytes(&self, idx: usize) -> &[u8] {
        self.rf.as_ref().map_or(&[], |r| r.pic.plane_done(idx))
    }
}

impl Drop for SharedRefPlanes {
    fn drop(&mut self) {
        if let Some(rf) = self.rf.take()
            && let Ok(rf) = Arc::try_unwrap(rf)
            && let Some(pool) = self.pool.upgrade()
        {
            pool.recycle_ref_frame(rf, false);
        }
    }
}

/// Sahipli çıktı karesinin tamponlarını tutan sahip; son paylaşan bırakınca
/// tamponlar çözücü havuzuna döner (dav1d resim havuzu gibi).
struct PooledPlanes {
    data: [Vec<u8>; 3],
    pool: alloc::sync::Weak<crate::decode::intra::DecodeBufPool>,
}

impl crate::frame::SharedPlanes for PooledPlanes {
    #[inline]
    fn plane_bytes(&self, idx: usize) -> &[u8] {
        self.data.get(idx).map_or(&[], Vec::as_slice)
    }
}

impl Drop for PooledPlanes {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            for v in core::mem::take(&mut self.data) {
                pool.put_u8_vec(v, false);
            }
        }
    }
}

/// Bütçe sınırı yokken sahipli çıktı karesinin tamponlarını havuza dönecek
/// biçimde devreder; sınırlı kipte kare olduğu gibi kalır.
fn pool_output_frame(pool: &WorkerPool, frame: Frame, has_limit: bool) -> Frame {
    if has_limit {
        return frame;
    }
    let weak = pool.buf_pool_weak();
    frame.into_shared_owner(move |data| Arc::new(PooledPlanes { data, pool: weak }))
}

/// Bütçe sınırı yokken ve film grain uygulanmayacakken referans karesini
/// kopyasız paylaşan çıktı karesi kurar (dav1d'nin referans sayımlı çıktısı).
/// Yerleşim paylaşıma uygun değilse `None` döner.
fn shared_output_frame(pool: &WorkerPool, rf: &Arc<RefFrame>) -> Option<Frame> {
    let src: Arc<dyn crate::frame::SharedPlanes> = Arc::new(SharedRefPlanes {
        rf: Some(Arc::clone(rf)),
        pool: pool.buf_pool_weak(),
    });
    Frame::from_shared(
        rf.pic.width,
        rf.pic.height,
        rf.chroma,
        rf.bd,
        &src,
        rf.pic.stride,
    )
}

/// Paylaşılan `Arc<RefFrame>` içindeki `PicBuf` düzlemlerinden tek geçişte çıktı
/// [`Frame`]'ini üretir (`show_existing_frame` ve boru hattı referans yolu; `4.A.1`).
fn build_output_frame_from_ref(
    apply_grain_cfg: bool,
    dsp: &DspDispatch,
    pool: &WorkerPool,
    rf: &Arc<RefFrame>,
    output_seq: u64,
    tools: &mut ToolCounts,
    butce: &Butce,
) -> Result<Frame> {
    use crate::decode::filmgrain;
    let fg = &rf.hdr.film_grain;
    let d = &fg.data;
    let grain = apply_grain_cfg && filmgrain::has_grain(d);
    let (lens, total) =
        Frame::plane_byte_lens_and_total(rf.pic.width, rf.pic.height, rf.chroma, rf.bd)?;
    if !grain
        && !butce.has_limit()
        && let Some(frame) = shared_output_frame(pool, rf)
    {
        // Muhasebe kopya yoluyla aynı kalır (`allocation_peak` sınır olarak kullanılabilir).
        butce.ayir(total)?;
        return Ok(frame);
    }
    let bufs = pool.buf_pool().take_u8_triple(lens, butce.has_limit());
    if !grain {
        return Frame::new_from_shared_pic_in(
            rf.pic.width,
            rf.pic.height,
            rf.chroma,
            rf.bd,
            rf,
            |r, idx| (r.pic.plane_done(idx), r.pic.stride[idx]),
            bufs,
            butce,
            pool,
        );
    }
    fill_fg_tools(fg, tools);
    crate::dsp::profil_bd!(rf.bd);
    filmgrain::apply_grain_from_ref_pic(
        rf,
        d,
        rf.mc_identity,
        dsp.for_bit_depth(rf.bd).fg(),
        filmgrain::trace_picture(output_seq),
        bufs,
        butce,
        pool,
    )
    .map(|frame| pool_output_frame(pool, frame, butce.has_limit()))
}

/// Sequence header hatasını OBU yükü tabanından paket tabanına taşır.
fn rebase_payload_error(err: Error, base_bits: usize) -> Error {
    match err {
        Error::Bitstream(e) => Error::Bitstream(BitstreamError::new(
            e.kind,
            e.bit_offset.saturating_add(base_bits),
        )),
        other => other,
    }
}

/// OBU yüküne göre konumlu bit akışı hatası.
fn payload_error(obu: &Obu<'_>, kind: BitstreamErrorKind) -> Error {
    Error::Bitstream(BitstreamError::new(kind, obu.payload_offset_bits()))
}

/// Bir frame header / frame / tile group OBU'sunu işler.
/// Ayrıştırma ayarları (`Config`'den; paket başına kopyalanır).
#[derive(Clone, Copy, Debug)]
struct ParseOpts {
    /// dav1d `frame_size_limit` (0 = sınırsız).
    frame_size_limit: u64,
    /// dav1d `strict_std_compliance`.
    strict: bool,
}

/// dav1d `src/obu.c:1300-1304` kare alanı sınırı.
///
/// `limit == 0` **sınırsızdır** (dav1d varsayılanı, `src/lib.c:82`). Sıfırdan
/// farklıysa `width[1] * height > limit` olan kare başlığı reddedilir
/// (`DAV1D_ERR(ERANGE)`); çarpım `u64`'te taşmaz (kenar boşlukları `saturating`).
fn frame_size_exceeds(width: i32, height: i32, limit: u64) -> bool {
    if limit == 0 {
        return false;
    }
    u64::from(width.unsigned_abs()).saturating_mul(u64::from(height.unsigned_abs())) > limit
}

/// Bekleyen karenin tile sayısı (`cols × rows`; bekleyen kare yoksa 0).
fn current_tiles(state: &HeaderReferenceState) -> u16 {
    state
        .current()
        .map_or(0, |h| u16::from(h.tiling.cols) * u16::from(h.tiling.rows))
}

/// `parse_tile_hdr()` + bayt hizası (dav1d `src/obu.c:1154-1167`, `1333-1336`):
/// `(tile_start, tile_end, veri_ofseti)`.
fn tile_group_header(payload: &[u8], header: &FrameHeader) -> Result<(u16, u16, usize)> {
    let n_tiles = u32::from(header.tiling.cols) * u32::from(header.tiling.rows);
    let mut reader = BitReader::new(payload);
    let have_tile_pos = n_tiles > 1 && reader.read_bit()? != 0;
    let (start, end) = if have_tile_pos {
        let n_bits = u32::from(header.tiling.log2_cols) + u32::from(header.tiling.log2_rows);
        let start = reader.read_bits(n_bits)? as u16;
        let end = reader.read_bits(n_bits)? as u16;
        (start, end)
    } else {
        (0, n_tiles.saturating_sub(1) as u16)
    };
    reader.align_to_byte();
    let data_offset = reader.byte_position();
    if data_offset > payload.len() {
        return Err(BitstreamError::new(
            BitstreamErrorKind::InvalidTileGroup("tile group başlığı OBU'yu aştı"),
            reader.bit_position(),
        )
        .into());
    }
    Ok((start, end, data_offset))
}

/// Tile group'ları tile'lara böler (dav1d `dav1d_decode_frame_init_cdf`,
/// `src/decode.c:3159-3189`); boyut hatası **geç** hatadır. Tile verisi
/// kopyalanmaz (P38): dilimler bekleyen tile group verisine bakar.
fn split_tile_groups<'b, 'g>(
    groups: &'g [TileGroupRaw],
    header: &FrameHeader,
    butce: &'b Butce,
) -> Result<crate::frame::butce::Gecici<'b, &'g [u8]>> {
    let n = usize::from(header.tiling.cols) * usize::from(header.tiling.rows);
    let n_bytes = usize::from(header.tiling.n_bytes);
    let mut tiles = butce.gecici(n, &[][..])?;
    for group in groups {
        let data = &group.data[..];
        let mut pos = 0usize;
        let mut size = data.len();
        for j in group.start..=group.end {
            let tile_sz = if j == group.end {
                size
            } else {
                if n_bytes > size {
                    return Err(Error::InvalidData(
                        "tile boyut alanı tile grubunu aşıyor (decode.c 3168)",
                    ));
                }
                let mut sz = 0usize;
                for k in 0..n_bytes {
                    sz |= usize::from(data[pos + k]) << (8 * k);
                }
                pos += n_bytes;
                size -= n_bytes;
                let Some(sz) = sz.checked_add(1).filter(|&s| s <= size) else {
                    return Err(Error::InvalidData(
                        "tile boyutu tile grubunu aşıyor (decode.c 3174)",
                    ));
                };
                sz
            };
            let Some(slot) = tiles.get_mut(usize::from(j)) else {
                return Err(Error::InvalidData("tile indeksi aralık dışında"));
            };
            *slot = &data[pos..pos + tile_sz];
            pos += tile_sz;
            size -= tile_sz;
        }
    }
    Ok(tiles)
}

/// Metadata OBU denetimleri (birim test yardımcısı):
/// `metadata_type` leb128 hatası; HDR CLL (32 bit) ve HDR MDCV (192 bit)
/// yükünün taşması ya da trailing bits hatası.
#[cfg(test)]
fn validate_metadata(obu: &Obu<'_>, strict: bool) -> Result<()> {
    let base = obu.payload_offset_bits();
    let mut reader = BitReader::new(obu.payload);
    let meta_type = reader
        .read_uleb128()
        .map_err(|err| rebase_payload_error(err, base))?;
    let bits = match meta_type {
        1 => 32,  // OBU_META_HDR_CLL
        2 => 192, // OBU_META_HDR_MDCV
        _ => return Ok(()),
    };
    for _ in 0..bits / 16 {
        reader
            .read_bits(16)
            .map_err(|err| rebase_payload_error(err, base))?;
    }
    reader
        .read_trailing_bits(strict)
        .map_err(|err| rebase_payload_error(err, base))
}

/// Dizi başlığının piksel biçimi (`decode_frame` ile aynı eşleme).
fn frame_format(
    seq: &SequenceHeader,
) -> Result<(crate::frame::ChromaFormat, crate::frame::BitDepth)> {
    use crate::frame::{BitDepth, ChromaFormat};
    let chroma = match seq.layout.raw() {
        0 => ChromaFormat::Monochrome,
        1 => ChromaFormat::C420,
        2 => ChromaFormat::C422,
        _ => ChromaFormat::C444,
    };
    let bd = match seq.hbd {
        0 => BitDepth::Eight,
        1 => BitDepth::Ten,
        2 => BitDepth::Twelve,
        _ => return Err(Error::Unsupported("geçersiz seq hbd")),
    };
    Ok((chroma, bd))
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{Decoder, DecoderState};
    use crate::api::{Config, Packet};
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::error::{Error, Result};

    /// Testler için MSB-first bit yazıcı.
    struct BitWriter {
        bits: Vec<u8>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn bit(&mut self, value: u32) {
            self.bits.push((value & 1) as u8);
        }

        fn bits(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                self.bit((value >> i) & 1);
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8)];
            for (i, bit) in self.bits.iter().enumerate() {
                if *bit != 0 {
                    out[i / 8] |= 1 << (7 - (i % 8));
                }
            }
            out
        }
    }

    /// Reduced still-picture sequence header yükü (S2a.1 asgari başlık).
    fn reduced_seq_header_payload() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(0, 3); // profile 0
        w.bit(1); // still_picture
        w.bit(1); // reduced_still_picture_header
        w.bits(0, 3); // major_level 0
        w.bits(0, 2); // minor_level 0
        w.bits(0, 4); // width_n_bits 1
        w.bits(0, 4); // height_n_bits 1
        w.bit(1); // max_width = 2
        w.bit(1); // max_height = 2
        w.bit(0); // sb128
        w.bit(0); // filter_intra
        w.bit(0); // intra_edge_filter
        w.bit(0); // super_res
        w.bit(0); // cdef
        w.bit(0); // restoration
        w.bit(0); // high_bitdepth
        w.bit(0); // mono_chrome
        w.bit(0); // color_description_present
        w.bit(0); // color_range
        w.bits(0, 2); // chroma_sample_position
        w.bit(0); // separate_uv_delta_q
        w.bit(0); // film_grain_present
        w.bit(1); // trailing_one_bit
        while !w.bits.len().is_multiple_of(8) {
            w.bit(0);
        }
        w.bytes()
    }

    /// Non-reduced, tek operating point'li, istenen idc'yi taşıyan başlık yükü.
    fn seq_header_payload_with_idc(idc: u16) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(0, 3); // profile 0
        w.bit(0); // still
        w.bit(0); // reduced
        w.bit(0); // timing_info_present
        w.bit(0); // display_model_info_present
        w.bits(0, 5); // 1 operating point
        w.bits(u32::from(idc), 12);
        w.bits(0, 3); // major 2
        w.bits(0, 2); // minor
        w.bits(0, 4); // width_n_bits 1
        w.bits(0, 4); // height_n_bits 1
        w.bit(0); // max_width = 1
        w.bit(0); // max_height = 1
        w.bit(0); // frame_id_numbers_present
        w.bit(0); // sb128
        w.bit(0); // filter_intra
        w.bit(0); // intra_edge_filter
        w.bit(0); // inter_intra
        w.bit(0); // masked_compound
        w.bit(0); // warped_motion
        w.bit(0); // dual_filter
        w.bit(0); // order_hint
        w.bit(0); // screen_content_tools ilk
        w.bit(0); // ikinci -> OFF
        // force_integer_mv okunmaz (OFF)
        w.bit(0); // super_res
        w.bit(0); // cdef
        w.bit(0); // restoration
        w.bit(0); // high_bitdepth
        w.bit(0); // mono
        w.bit(0); // color_description_present
        w.bit(0); // color_range
        w.bits(0, 2); // chr
        w.bit(0); // separate_uv_delta_q
        w.bit(0); // film_grain_present
        w.bit(1); // trailing_one_bit
        while !w.bits.len().is_multiple_of(8) {
            w.bit(0);
        }
        w.bytes()
    }

    /// Sequence header OBU'su (boyut alanı = 1, yük = `payload`).
    fn seq_header_obu(payload: &[u8]) -> Vec<u8> {
        let mut packet = vec![0x0A];
        write_uleb128(payload.len() as u64, &mut packet);
        packet.extend_from_slice(payload);
        packet
    }

    fn write_uleb128(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    #[test]
    fn frame_size_limit_sinir_semantigi() {
        use super::frame_size_exceeds;
        // 0 = sınırsız (dav1d varsayılanı).
        assert!(!frame_size_exceeds(65536, 65536, 0));
        // Tam sınır kabul, bir fazlası ret (4096*4096).
        assert!(!frame_size_exceeds(4096, 4096, 4096 * 4096));
        assert!(frame_size_exceeds(4097, 4096, 4096 * 4096));
        // Ölçülen 22 zaman aşımı karesi (test7740 paket 4) sınırı aşar.
        assert!(frame_size_exceeds(13312, 3040, 4096 * 4096));
    }

    /// P38 taşma sınıfı: kare alanı `u64`'te doygun çarpımla hesaplanır;
    /// AV1 sınırı (65 536²) ve `i32` uçları taşmaz.
    #[test]
    fn tasma_kare_alani_ve_tile_boyutu_tasmaz() {
        use super::{TileGroupRaw, frame_size_exceeds, split_tile_groups};
        use crate::bitstream::frame_header::FrameHeader;
        assert!(frame_size_exceeds(65536, 65536, 4096 * 4096));
        // (2^31 − 1)² ≈ 2^62: `u64`'e sığar.
        assert!(frame_size_exceeds(i32::MAX, i32::MAX, 1 << 61));
        assert!(!frame_size_exceeds(i32::MAX, i32::MAX, u64::MAX));
        assert!(!frame_size_exceeds(i32::MIN, 0, 1));
        // 4 baytlık tile boyutu alanının en büyük değeri (2^32 bayt) taşmaz,
        // kalan veriyi aştığı için hata olur.
        let mut h = FrameHeader::default();
        h.tiling.cols = 2;
        h.tiling.rows = 1;
        h.tiling.n_bytes = 4;
        let groups = [TileGroupRaw {
            start: 0,
            end: 1,
            data: vec![0xFF, 0xFF, 0xFF, 0xFF, 0xA0],
        }];
        let b = crate::frame::butce::Butce::yeni(None, 0);
        assert!(split_tile_groups(&groups, &h, &b).is_err());
    }

    #[test]
    fn frame_size_limit_yapilandirmada_korunur() {
        let config = Config {
            frame_size_limit: 4096 * 4096,
            ..Config::default()
        };
        assert_eq!(config.validate(), Ok(()));
        assert_eq!(config.frame_size_limit, 16_777_216);
        assert_eq!(Config::default().frame_size_limit, 0);
    }

    #[test]
    fn kurulum_yapilandirmayi_dogrular() {
        assert!(Decoder::new(Config::default()).is_ok());

        let bad_budget = Config {
            allocation_limit: Some(0),
            ..Config::default()
        };
        assert!(matches!(
            Decoder::new(bad_budget),
            Err(Error::InvalidArgument(_))
        ));
    }

    /// Süreç genelindeki DSP kurulum sırası tablosu çözücünün kalıcı tabanında sayılır: boş bir
    /// `n_fc = 1` çözücünün kalıcı tabanı yalnız bu tablodan oluşur (diğer bütün terimler
    /// kapasitesi sıfır kaplardır).
    #[test]
    fn kalici_taban_dsp_kurulum_tablosunu_sayar() {
        let decoder = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        let tablo = crate::dsp::kurulum_sirasi_bayt();
        if !CpuFlags::detect().is_empty() {
            // SIMD çözücü kurulumu tabloyu ayırmıştır.
            assert!(tablo > 0);
        }
        assert_eq!(decoder.kalici_bayt(), tablo);
    }

    #[test]
    fn kurulumda_cpu_bayraklari_ve_dsp_bir_kez_belirlenir() {
        let decoder = Decoder::new(Config {
            cpu_mask: CpuFlags::AVX2,
            ..Config::default()
        })
        .expect("kurulum başarılı olmalı");

        assert!(
            !decoder.cpu_flags().contains(CpuFlags::AVX2),
            "kullanıcı maskesi AVX2 yolunu kapatmalı"
        );
        assert_eq!(
            decoder.cpu_flags(),
            CpuFlags::detect().difference(CpuFlags::AVX2)
        );
        // P30: AVX2 kapalıyken hiçbir yuva AVX2 gövdesi tutmaz; diğer
        // düzeylerin (SSSE3, SSE4.1, AVX512ICL) atamaları planla aynıdır.
        let states = decoder.dsp().slot_states();
        assert!(
            states.iter().all(|s| s.implementation != "avx2"),
            "AVX2 kapalıyken AVX2 yuvası olmamalı"
        );
        assert_eq!(
            states,
            crate::dsp::DspDispatch::planned_slot_states(decoder.cpu_flags())
        );
    }

    /// F3a: dav1d `--cpumask` düzeyleri çözücü kurulumunda uygulanır; `none`
    /// düzeyinde hiçbir ISA yuvası atanmaz ve etkin çekirdekler skaler
    /// gövdelerdir (zorlanmış skaler kip).
    #[test]
    fn cpu_duzeyi_kurulumda_uygulanir() {
        use crate::cpu::{CpuLevel, test_duzeyi::MIMARI_DUZEYLERI};
        let detected = CpuFlags::detect();
        for &level in MIMARI_DUZEYLERI {
            let decoder = Decoder::new(Config {
                cpu_mask: level.cpu_mask(),
                ..Config::default()
            })
            .expect("kurulum başarılı olmalı");
            assert_eq!(decoder.cpu_flags(), detected.intersection(level.allowed()));
            assert_eq!(
                decoder.dsp(),
                &DspDispatch::select(detected.intersection(level.allowed()))
            );
        }
        let skaler = Decoder::new(Config {
            cpu_mask: CpuLevel::None.cpu_mask(),
            ..Config::default()
        })
        .expect("kurulum başarılı olmalı");
        assert!(skaler.cpu_flags().is_empty());
        assert_eq!(skaler.dsp().assigned_count(), 0);
        // P30: yuva kimliği seçim kaydıyla (işlev adresi karşılaştırılmaz).
        for field in ["dir", "fb[0]", "fb[1]", "fb[2]"] {
            assert_eq!(
                skaler
                    .dsp()
                    .slot_implementation(crate::frame::BitDepth::Eight, "cdef", field),
                "skaler"
            );
        }
        let tam = Decoder::new(Config::default()).expect("kurulum başarılı olmalı");
        assert_eq!(tam.cpu_flags(), detected);
        // P30: yuva başına en çok bir aday atanır (düzeyler üst üste yazar).
        assert_eq!(
            tam.dsp().assigned_count(),
            crate::dsp::DspDispatch::planned_slot_states(detected)
                .iter()
                .filter(|s| s.is_assigned())
                .count()
        );
    }

    #[test]
    fn durum_makinesi_flush_ve_reset() {
        let mut decoder = Decoder::new(Config::default()).expect("kurulum başarılı olmalı");
        assert_eq!(decoder.state(), DecoderState::Ready);

        decoder.flush();
        assert_eq!(decoder.state(), DecoderState::Draining);
        decoder.flush();
        assert_eq!(decoder.state(), DecoderState::Draining, "flush idempotent");

        assert_eq!(
            decoder.send_packet(&Packet::new(&[0x0A, 0x0B])),
            Err(Error::InvalidState(
                "flush sonrası send_packet: önce reset() çağrılmalı"
            ))
        );

        decoder.reset();
        assert_eq!(decoder.state(), DecoderState::Ready);

        // reset sonrası hata artık durum hatası değil, bit akışı hatasıdır.
        assert!(matches!(
            decoder.send_packet(&Packet::new(&[0x0A, 0x0B])),
            Err(Error::Bitstream(_))
        ));
    }

    #[test]
    fn sequence_header_paketten_ayristirilip_saklanir() {
        let payload = reduced_seq_header_payload();
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        assert!(decoder.sequence_header().is_none());
        decoder
            .send_packet(&Packet::new(&seq_header_obu(&payload)))
            .expect("sequence header kabul edilmeli");
        let header = decoder.sequence_header().expect("saklandı");
        assert_eq!(header.profile, 0);
        assert!(header.still_picture);
        assert_eq!(header.max_width, 2);
        assert_eq!(header.max_height, 2);
        assert_eq!(decoder.sequence_header_updates(), 1);
        assert_eq!(decoder.operating_point_idc(), 0);
        // Bu paket kare tamamlamaz: çıktı yok.
        assert!(matches!(decoder.receive_frame(), Ok(None)));
    }

    #[test]
    fn obu_has_size_field_sifir_ve_coklu_obu() {
        let payload = reduced_seq_header_payload();
        // TD + seq header (boyut alanı YOK: paketin kalanını kaplar).
        let mut packet = vec![0x12, 0x00, 0x08];
        packet.extend_from_slice(&payload);
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder
            .send_packet(&Packet::new(&packet))
            .expect("boyut alanı olmayan OBU");
        assert!(decoder.sequence_header().is_some());

        // Aynı pakette iki sequence header: ikisi de uygulanır, sonuncusu
        // etkin olur (dav1d aynı davranış: her sequence header işlenir).
        let mut packet = seq_header_obu(&payload);
        packet.extend_from_slice(&seq_header_obu(&payload));
        decoder
            .send_packet(&Packet::new(&packet))
            .expect("iki sequence header");
        assert_eq!(decoder.sequence_header_updates(), 3);
    }

    #[test]
    fn operating_point_katman_suzgeci_calisir() {
        // idc = 0x101: yalnız temporal 0 + spatial 0 katmanları seçili.
        let header = seq_header_obu(&seq_header_payload_with_idc(0x101));
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder
            .send_packet(&Packet::new(&header))
            .expect("sequence header");
        assert_eq!(decoder.operating_point_idc(), 0x101);

        // Uzantılı frame OBU (tip 6), spatial_id=1 -> süzülür.
        // 0x34 = 0 0110 1 0 0: frame, extension var, boyut alanı yok.
        // Uzantı baytı 0b0000_1000: temporal_id=0, spatial_id=1.
        let filtered = [0x34, 0b0000_1000];
        decoder
            .send_packet(&Packet::new(&filtered))
            .expect("süzme hatasız");
        assert_eq!(decoder.layer_obus_skipped(), 1);

        // temporal_id=0, spatial_id=0 -> katmanda; atlanmaz. Metadata OBU
        // (tip 5): `metadata_type` 6 (kayıtsız) dav1d gibi yok sayılır.
        // 0x2C = 0 0101 1 0 0: metadata, extension var, boyut alanı yok.
        let kept = [0x2C, 0b0000_0000, 0x06];
        decoder.send_packet(&Packet::new(&kept)).expect("katmanda");
        assert_eq!(decoder.layer_obus_skipped(), 1);
    }

    /// dav1d `gen_picture` (`src/lib.c:409-417`): hatalı OBU'dan **önceki**
    /// OBU'ların etkisi kalır, paketin kalanı atılır.
    #[test]
    fn bozuk_paket_hataya_kadar_uygulanir() {
        let payload = reduced_seq_header_payload();
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder
            .send_packet(&Packet::new(&seq_header_obu(&payload)))
            .expect("sequence header");
        let before = decoder.sequence_header().cloned();

        // İkinci sequence header + sonunda boyutu taşan OBU: ilk OBU
        // uygulanır, hata döner.
        let mut packet = seq_header_obu(&payload);
        packet.extend_from_slice(&[0x0A, 0x05]); // boyut 5 > kalan 0
        assert!(matches!(
            decoder.send_packet(&Packet::new(&packet)),
            Err(Error::Bitstream(_))
        ));
        assert_eq!(decoder.sequence_header(), before.as_ref());
        assert_eq!(decoder.sequence_header_updates(), 2);

        // Yasak bit (`obu_forbidden_bit`) dav1d kütüphane varsayılanında
        // (`strict_std_compliance = 0`) yok sayılır; katı uyumda hatadır.
        assert_eq!(decoder.send_packet(&Packet::new(&[0x80])), Ok(()));
        let mut strict = Decoder::new(Config {
            strict_std_compliance: true,
            ..Config::default()
        })
        .expect("kurulum");
        assert!(matches!(
            strict.send_packet(&Packet::new(&[0x80])),
            Err(Error::Bitstream(_))
        ));
    }

    /// `Clone` bağımsız kopya verir: kopyaya gönderilen paket aslını etkilemez.
    #[test]
    fn klon_bagimsiz_durum_tasir() {
        let payload = reduced_seq_header_payload();
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder
            .send_packet(&Packet::new(&seq_header_obu(&payload)))
            .expect("sequence header");
        let mut fork = decoder.clone();
        assert_eq!(fork.sequence_header(), decoder.sequence_header());
        fork.send_packet(&Packet::new(&seq_header_obu(&payload)))
            .expect("ikinci sequence header");
        assert_eq!(fork.sequence_header_updates(), 2);
        assert_eq!(decoder.sequence_header_updates(), 1);
        fork.reset();
        assert!(fork.sequence_header().is_none());
        assert!(decoder.sequence_header().is_some());
    }

    #[test]
    fn reset_ayristirma_durumunu_temizler() {
        let payload = reduced_seq_header_payload();
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder
            .send_packet(&Packet::new(&seq_header_obu(&payload)))
            .expect("sequence header");
        decoder.reset();
        assert!(decoder.sequence_header().is_none());
        assert_eq!(decoder.sequence_header_updates(), 0);
        assert_eq!(decoder.operating_point_idc(), 0);
        assert_eq!(decoder.layer_obus_skipped(), 0);
        assert_eq!(decoder.state(), DecoderState::Ready);
    }

    #[test]
    fn bos_paket_ve_yalniz_td_paketi_hatasizdir() {
        let mut decoder = Decoder::new(Config::default()).expect("kurulum");
        decoder.send_packet(&Packet::new(&[])).expect("boş paket");
        decoder
            .send_packet(&Packet::new(&[0x12, 0x00]))
            .expect("TD");
        assert!(decoder.sequence_header().is_none());
        assert_eq!(decoder.sequence_header_updates(), 0);
    }

    #[test]
    fn cozme_yollari_panik_uretmez() {
        let mut decoder = Decoder::new(Config::default()).expect("kurulum başarılı olmalı");
        // Sequence header OBU'su, boyut alanı kalan bayttan büyük.
        let result: Result<()> = decoder.send_packet(&Packet::new(&[0x0A, 0x05]));
        assert!(matches!(result, Err(Error::Bitstream(_))));
        assert!(matches!(decoder.receive_frame(), Ok(None)));

        decoder.flush();
        assert!(matches!(decoder.receive_frame(), Ok(None)));
    }

    /// dav1d `dav1d_decode_frame_init_cdf` (`src/decode.c:3159-3189`): tile
    /// boyutları çözme aşamasında ayrıştırılır; taşma **geç** hatadır.
    #[test]
    fn tile_gruplari_dav1d_gibi_bolunur() {
        use super::{TileGroupRaw, split_tile_groups};
        use crate::bitstream::frame_header::FrameHeader;
        let mut h = FrameHeader::default();
        h.tiling.cols = 2;
        h.tiling.rows = 1;
        h.tiling.n_bytes = 1;
        let group = TileGroupRaw {
            start: 0,
            end: 1,
            data: vec![0x01, 0xA0, 0xA1, 0xB0],
        };
        let groups = [group];
        let b = crate::frame::butce::Butce::yeni(None, 0);
        let tiles = split_tile_groups(&groups, &h, &b).expect("bölünür");
        assert_eq!(&*tiles, &[&[0xA0u8, 0xA1][..], &[0xB0][..]]);
        let over = TileGroupRaw {
            start: 0,
            end: 1,
            data: vec![0x05, 0xA0],
        };
        assert!(split_tile_groups(&[over], &h, &b).is_err());
        let short = TileGroupRaw {
            start: 0,
            end: 1,
            data: Vec::new(),
        };
        assert!(split_tile_groups(&[short], &h, &b).is_err());
    }

    /// dav1d `src/obu.c:1356-1515`: metadata türü leb128'i ve HDR CLL/MDCV
    /// yükü denetlenir; bilinmeyen türler yok sayılır.
    #[test]
    fn metadata_dav1d_gibi_denetlenir() {
        use super::validate_metadata;
        use crate::bitstream::split_next;
        let check = |payload: &[u8]| {
            let mut packet = vec![0x2A, payload.len() as u8];
            packet.extend_from_slice(payload);
            let mut offset = 0;
            let obu = split_next(&packet, &mut offset)
                .expect("OBU")
                .expect("OBU var");
            validate_metadata(&obu, false)
        };
        assert!(check(&[0x01, 0, 0, 0, 0, 0x80]).is_ok());
        assert!(check(&[0x01, 0, 0]).is_err());
        assert!(check(&[0x06]).is_ok());
        assert!(check(&[]).is_err());
        let mut mdcv = vec![0x02];
        mdcv.extend_from_slice(&[0u8; 24]);
        mdcv.push(0x80);
        assert!(check(&mdcv).is_ok());
        assert!(check(&mdcv[..20]).is_err());
    }

    #[test]
    fn decoder_send_ve_clone_sozlesmesini_saglar() {
        fn assert_send<T: Send>() {}
        assert_send::<Decoder>();
        let d = Decoder::new(Config {
            n_threads: 2,
            ..Config::default()
        })
        .expect("2 iş parçacıklı kurulum");
        let d2 = d.clone();
        assert_eq!(d2.config().n_threads, 2);
    }

    #[test]
    fn uzun_omurlu_decoder_varsayilan_kipte_sabit_bellek_tutar() {
        // 1x1 8-bit 4:2:0 AV1 anahtar kare (TD + Sequence Header + Keyframe).
        const PKT_1X1: &[u8] = &[
            0x12, 0x00, 0x0A, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7D, 0xFC, 0xC0, 0x20, 0x32,
            0x17, 0x10, 0x01, 0x91, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x68,
            0xD2, 0x16, 0x8C, 0x64, 0xBE, 0x2E, 0xC7, 0xDA, 0xEE, 0x96,
        ];

        // 1. Varsayılan kipte (`collect_diagnostics == false`): 1000 karelik döngüde
        //    `kalici_bayt()` ve `allocation_peak()` sabit kalır.
        let mut probe = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        assert!(!probe.collect_diagnostics());
        for _ in 0..10 {
            probe.send_packet(&Packet::new(PKT_1X1)).unwrap();
            let _ = probe.receive_frame().unwrap().unwrap();
        }
        let steady_peak = probe.allocation_peak();
        let steady_kalici = probe.kalici_bayt();

        let mut dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            allocation_limit: Some(steady_peak),
            ..Config::default()
        })
        .unwrap();
        for _ in 0..1_000 {
            dec.send_packet(&Packet::new(PKT_1X1))
                .expect("sabit bütçe altında 1000 kare çözülmeli");
            let frame = dec.receive_frame().unwrap().expect("kare üretilmeli");
            assert_eq!((frame.width(), frame.height()), (1, 1));
        }
        assert_eq!(dec.decoded_frames(), 1_000);
        assert_eq!(dec.frames_completed(), 1_000);
        assert!(dec.last_tool_counts().is_some());
        assert_eq!(dec.pending_frame_headers(), 0);
        assert!(dec.decoded_tool_counts().is_empty());
        assert_eq!(dec.kalici_bayt(), steady_kalici);
        assert!(dec.allocation_peak() <= steady_peak);

        // 2. `set_collect_diagnostics(true)` açıldığında geçmiş kayıtları çalışır.
        let mut dec_diag = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        dec_diag.set_collect_diagnostics(true);
        dec_diag.send_packet(&Packet::new(PKT_1X1)).unwrap();
        let _ = dec_diag.receive_frame().unwrap().unwrap();
        assert_eq!(dec_diag.pending_frame_headers(), 1);
        assert_eq!(dec_diag.drain_frame_headers().len(), 1);
        assert_eq!(dec_diag.drain_frame_output_flags(), vec![true]);
        assert_eq!(dec_diag.decoded_tool_counts().len(), 1);
    }

    /// T.35 bütçe testlerinin ortak 1x1 kare paketi.
    const T35_PKT_1X1: &[u8] = &[
        0x12, 0x00, 0x0A, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7D, 0xFC, 0xC0, 0x20, 0x32, 0x17,
        0x10, 0x01, 0x91, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x68, 0xD2, 0x16,
        0x8C, 0x64, 0xBE, 0x2E, 0xC7, 0xDA, 0xEE, 0x96,
    ];

    /// Geçerli bir ITU-T T.35 OBU (type=5 -> 0x2A, size, meta_type=4, country_code=0xB5, payload, 0x80).
    fn make_t35_obu(payload_len: usize, fill: u8) -> Vec<u8> {
        let body_len = 1 + 1 + payload_len + 1;
        let mut obu = Vec::with_capacity(2 + 4 + body_len);
        obu.push(0x2A); // OBU_METADATA, has_size_field=1
        let mut rem = body_len;
        loop {
            let mut b = (rem & 0x7F) as u8;
            rem >>= 7;
            if rem != 0 {
                b |= 0x80;
            }
            obu.push(b);
            if rem == 0 {
                break;
            }
        }
        obu.push(0x04); // OBU_META_ITUT_T35
        obu.push(0xB5); // country_code
        obu.resize(obu.len() + payload_len, fill);
        obu.push(0x80); // trailing_one_bit
        obu
    }

    #[test]
    fn itut_t35_metadata_butce_sinirina_uyar_ve_hata_sonrasi_durumu_korur() {
        const PKT_1X1: &[u8] = T35_PKT_1X1;

        let mut probe = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        probe.send_packet(&Packet::new(PKT_1X1)).unwrap();
        let _ = probe.receive_frame().unwrap().unwrap();
        let base_peak = probe.allocation_peak();

        // `allocation_limit = Some(base_peak + 256)` altında:
        // 1. Küçük (32 bayt) ITU-T T.35 OBU kabul edilmeli ve `parse.itut_t35` içinde saklanmalı.
        // 2. Bütçeyi aşan (1024 bayt) ikinci ITU-T T.35 OBU `Error::BudgetExceeded` döndürmeli
        //    ve ilk ITU-T T.35 girdisini bozmamalı (`e5fd231fe9`).
        // 3. Ardından gelen 1x1 kare paketi hatasız çözülmeli ve saklanan ilk T.35 metaverisini teslim etmeli.
        let mut dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            allocation_limit: Some(base_peak + 256),
            ..Config::default()
        })
        .unwrap();

        let small_t35 = make_t35_obu(32, 0x42);
        dec.send_packet(&Packet::new(&small_t35))
            .expect("küçük T.35 OBU bütçe içinde kabul edilmeli");
        assert_eq!(dec.parse.itut_t35.len(), 1);
        assert_eq!(dec.parse.itut_t35[0].country_code, 0xB5);
        assert_eq!(dec.parse.itut_t35[0].payload, vec![0x42; 32]);

        let huge_t35 = make_t35_obu(base_peak + 1024, 0x99);
        let err = dec
            .send_packet(&Packet::new(&huge_t35))
            .expect_err("bütçeyi aşan T.35 OBU BudgetExceeded döndürmeli");
        assert!(
            matches!(err, Error::BudgetExceeded { .. }),
            "beklenen BudgetExceeded, gelen: {err:?}"
        );
        // İlk T.35 girdisi hiç bozulmadan korunmuş olmalı:
        assert_eq!(dec.parse.itut_t35.len(), 1);
        assert_eq!(dec.parse.itut_t35[0].payload, vec![0x42; 32]);

        dec.send_packet(&Packet::new(PKT_1X1))
            .expect("T.35 bütçe hatası sonrası kare paketi temiz çözülmeli");
        let (frame, meta) = dec
            .receive_frame_capi(true)
            .unwrap()
            .expect("kare üretilmeli");
        assert_eq!((frame.width(), frame.height()), (1, 1));
        assert_eq!(meta.itut_t35.len(), 1);
        assert_eq!(meta.itut_t35[0].country_code, 0xB5);
        assert_eq!(meta.itut_t35[0].payload, vec![0x42; 32]);
        assert!(dec.parse.itut_t35.is_empty());

        // 4. `kalici_bayt()` doğrulaması: tek başına sığan (`512` B) T.35 yükü canlıyken
        //    kare çözümü (`base_peak + 512 > base_peak + 256`) `BudgetExceeded` üretmeli.
        let med_t35 = make_t35_obu(512, 0x77);
        dec.send_packet(&Packet::new(&med_t35))
            .expect("512 B T.35 tek başına bütçeye sığmalı");
        let frame_err = dec
            .send_packet(&Packet::new(PKT_1X1))
            .expect_err("512 B T.35 + kare çözümü bütçe sınırını aşmalı");
        assert!(
            matches!(frame_err, Error::BudgetExceeded { .. }),
            "beklenen BudgetExceeded, gelen: {frame_err:?}"
        );
    }

    /// Boru hattı yolunda (`n_threads >= 2`, `max_frame_delay >= 2`) bekleyen T.35 yükü
    /// bütçede yalnız bir kez sayılmalı: kare `grup_tutucu` payına geçerken taban da aynı
    /// baytları içerirse `taban + 1,5 X` sınırı altında gerçekte sığan kare reddedilir.
    #[test]
    fn itut_t35_boru_hattinda_butcede_bir_kez_sayilir() {
        const X: usize = 64 * 1024;
        let cfg = |allocation_limit: Option<usize>| Config {
            n_threads: 2,
            max_frame_delay: 2,
            allocation_limit,
            ..Config::default()
        };
        let mut probe = Decoder::new(cfg(None)).unwrap();
        probe.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        probe.flush();
        let _ = probe.receive_frame().unwrap().unwrap();
        let base_peak = probe.allocation_peak();

        let mut unlimited = Decoder::new(cfg(None)).unwrap();
        unlimited
            .send_packet(&Packet::new(&make_t35_obu(X, 0x5A)))
            .unwrap();
        unlimited.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        unlimited.flush();
        let _ = unlimited.receive_frame().unwrap().unwrap();
        let fark = unlimited.allocation_peak().saturating_sub(base_peak);
        assert!(
            fark < X + X / 2,
            "T.35 yükü tepe bütçeye bir kez eklenmeli: fark={fark}, X={X}"
        );

        let mut dec = Decoder::new(cfg(Some(base_peak + X + X / 2))).unwrap();
        dec.send_packet(&Packet::new(&make_t35_obu(X, 0x5A)))
            .expect("T.35 OBU bütçe içinde kabul edilmeli");
        dec.send_packet(&Packet::new(T35_PKT_1X1))
            .expect("T.35 yükü bir kez sayıldığında kare bütçeye sığmalı");
        dec.flush();
        let (frame, meta) = dec
            .receive_frame_capi(true)
            .unwrap()
            .expect("kare üretilmeli");
        assert_eq!((frame.width(), frame.height()), (1, 1));
        assert_eq!(meta.itut_t35.len(), 1);
        assert_eq!(meta.itut_t35[0].payload.len(), X);
    }

    #[test]
    fn coklu_show_existing_frame_kuyruk_ve_baslik_buyumesi_butce_sinirina_uyar() {
        const SHOW_EXISTING_0: [u8; 3] = [0x1A, 0x01, 0x88];
        const REPEAT_COUNT: usize = 160;
        let mut many_show = Vec::with_capacity(REPEAT_COUNT * SHOW_EXISTING_0.len());
        for _ in 0..REPEAT_COUNT {
            many_show.extend_from_slice(&SHOW_EXISTING_0);
        }

        let mut probe = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        probe.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let _ = probe.receive_frame().unwrap().unwrap();
        let keyframe_peak = probe.allocation_peak();
        probe.send_packet(&Packet::new(&many_show)).unwrap();
        let peak = probe.allocation_peak();
        assert!(peak > keyframe_peak);

        let mut ok_dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            allocation_limit: Some(peak),
            ..Config::default()
        })
        .unwrap();
        ok_dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let _ = ok_dec.receive_frame().unwrap().unwrap();
        ok_dec
            .send_packet(&Packet::new(&many_show))
            .expect("allocation_peak() sınırında çoklu show_existing_frame kabul edilmeli");
        assert!(ok_dec.allocation_peak() <= peak);
        for _ in 0..REPEAT_COUNT {
            assert!(ok_dec.receive_frame().unwrap().is_some());
        }

        let mut tight_dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            allocation_limit: Some(peak - 1),
            ..Config::default()
        })
        .unwrap();
        tight_dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let _ = tight_dec.receive_frame().unwrap().unwrap();
        let err = tight_dec.send_packet(&Packet::new(&many_show)).expect_err(
            "allocation_peak() - 1 sınırında çoklu show_existing_frame BudgetExceeded vermeli",
        );
        assert!(
            matches!(err, Error::BudgetExceeded { .. }),
            "beklenen BudgetExceeded, gelen: {err:?}"
        );
        assert!(
            tight_dec.allocation_peak() < peak,
            "tepe ({}) sınırı ({}) aşmamalı",
            tight_dec.allocation_peak(),
            peak - 1
        );
    }

    #[test]
    fn boru_hatti_show_existing_allocation_peak_ve_last_error_packet_tag_dogrulanir() {
        const SHOW_EXISTING_0: [u8; 3] = [0x1A, 0x01, 0x88];
        const REPEAT_COUNT: usize = 32;
        let mut many_show = Vec::with_capacity(REPEAT_COUNT * SHOW_EXISTING_0.len());
        for _ in 0..REPEAT_COUNT {
            many_show.extend_from_slice(&SHOW_EXISTING_0);
        }

        // 1. `n_threads = 2, max_frame_delay = 2` boru hattında `allocation_limit = Some(probe.allocation_peak())`
        //    aynı girdiyi sahte `BudgetExceeded` olmadan çözmeli.
        let mut probe = Decoder::new(Config {
            n_threads: 2,
            max_frame_delay: 2,
            ..Config::default()
        })
        .unwrap();
        probe.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        probe.send_packet(&Packet::new(&many_show)).unwrap();
        probe.flush();
        while probe.receive_frame().unwrap().is_some() {}
        let peak = probe.allocation_peak();

        let mut ok_dec = Decoder::new(Config {
            n_threads: 2,
            max_frame_delay: 2,
            allocation_limit: Some(peak),
            ..Config::default()
        })
        .unwrap();
        ok_dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        ok_dec
            .send_packet(&Packet::new(&many_show))
            .expect("boru hattında allocation_peak() sınırında show_existing kabul edilmeli");
        ok_dec.flush();
        let mut out_count = 0usize;
        while ok_dec.receive_frame().unwrap().is_some() {
            out_count += 1;
        }
        assert_eq!(out_count, 1 + REPEAT_COUNT);

        // 2. `send_packet_capi` ve `step_one_obu_capi` çağrıları `last_error_packet_tag` alanını sıfırlamalı.
        let mut tag_dec = Decoder::new(Config::default()).unwrap();
        assert!(
            tag_dec
                .send_packet_capi(&Packet::new(&SHOW_EXISTING_0), 42)
                .is_err()
        );
        tag_dec.last_error_packet_tag = Some(42);
        tag_dec
            .send_packet_capi(&Packet::new(T35_PKT_1X1), 99)
            .unwrap();
        assert_eq!(tag_dec.last_error_packet_tag(), None);
    }

    #[test]
    fn boru_hatti_paylasilan_out_slot_atlanan_kare_sonrasi_show_existing_korur() {
        const SHOW_EXISTING_0: [u8; 3] = [0x1A, 0x01, 0x88];

        // `T35_PKT_1X1` sequence header'ı altında `FrameType::Intra` (`refresh_frame_flags = 0xFF`)
        // 1x1 lossless OBU_FRAME paketi oluşturur (`DecodeFrameType::Key` kipinde atlanır ve
        // `slot_promises[0..8]` yuvalarını temizler).
        fn make_skipped_intra_refresh_all(seq: &crate::bitstream::SequenceHeader) -> Vec<u8> {
            use crate::bitstream::AdaptiveBoolean;
            let mut bits: Vec<u8> = Vec::new();
            let mut push_bits = |val: u32, n: u32| {
                for i in (0..n).rev() {
                    bits.push(((val >> i) & 1) as u8);
                }
            };
            push_bits(0, 1); // show_existing_frame = 0
            push_bits(2, 2); // frame_type = Intra (2)
            push_bits(1, 1); // show_frame = 1
            push_bits(1, 1); // error_resilient_mode = 1
            push_bits(1, 1); // disable_cdf_update = 1
            if seq.screen_content_tools == AdaptiveBoolean::Adaptive {
                push_bits(0, 1); // allow_screen_content_tools = 0
            }
            if seq.frame_id_numbers_present {
                push_bits(0, u32::from(seq.frame_id_n_bits));
            }
            push_bits(0, 1); // frame_size_override = 0
            if seq.order_hint {
                push_bits(0, u32::from(seq.order_hint_n_bits));
            }
            push_bits(0xFF, 8); // refresh_frame_flags = 0xFF
            if seq.super_res {
                push_bits(0, 1); // super_res.enabled = 0
            }
            push_bits(0, 1); // have_render_size = 0
            push_bits(1, 1); // uniform_tile_spacing = 1 (1x1 -> log2_cols=0, log2_rows=0)
            push_bits(0, 8); // yac = 0 (all_lossless)
            push_bits(0, 1); // ydc_delta_present = 0
            if !seq.monochrome {
                push_bits(0, 1); // udc_delta_present = 0
                push_bits(0, 1); // uac_delta_present = 0
            }
            push_bits(0, 1); // using_qmatrix = 0
            push_bits(0, 1); // segmentation.enabled = 0
            push_bits(0, 1); // reduced_txtp_set = 0
            if seq.film_grain_present {
                push_bits(0, 1); // film_grain.present = 0
            }
            while !bits.len().is_multiple_of(8) {
                bits.push(0);
            }
            let mut payload = vec![0u8; bits.len() / 8];
            for (i, &b) in bits.iter().enumerate() {
                if b != 0 {
                    payload[i / 8] |= 1 << (7 - (i % 8));
                }
            }
            payload.push(0x80); // 1-karolu kukla tile yükü
            let mut obu = vec![0x32, payload.len() as u8];
            obu.extend_from_slice(&payload);
            obu
        }

        let mut dec = Decoder::new(Config {
            n_threads: 2,
            max_frame_delay: 2,
            ..Config::default()
        })
        .unwrap();
        dec.set_decode_frame_type(super::DecodeFrameType::Key);

        // Paket 1: Keyframe (uçuşa alınır, `out_slot` -> `slot_promises[0..8]`).
        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let seq = dec.sequence_header().unwrap().clone();
        // Paket 2: `show_existing_frame(0)` (`in_flight` içinde `out_slot` vaadini paylaşır).
        dec.send_packet(&Packet::new(&SHOW_EXISTING_0)).unwrap();
        // Paket 3: `DecodeFrameType::Key` nedeniyle atlanan `Intra` (`refresh_frame_flags = 0xFF`)
        // `slot_promises[0..8]` yuvalarını `None` yapar; ancak Paket 2 halen `out_slot`'u tutmaktadır!
        let pkt3 = make_skipped_intra_refresh_all(&seq);
        dec.send_packet(&Packet::new(&pkt3)).unwrap();

        dec.flush();
        let mut frames = 0usize;
        while dec.receive_frame().unwrap().is_some() {
            frames += 1;
        }
        assert_eq!(
            frames, 2,
            "hem Paket 1 (Keyframe) hem Paket 2 (show_existing_frame) kayıpsız üretilmeli"
        );
    }

    #[test]
    fn boru_hatti_klonlama_ucus_karesi_butce_ve_referans_tutarliligi() {
        const SHOW_EXISTING_0: [u8; 3] = [0x1A, 0x01, 0b1000_0000];
        let mut dec = Decoder::new(Config {
            n_threads: 2,
            max_frame_delay: 2,
            ..Config::default()
        })
        .unwrap();
        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        dec.send_packet(&Packet::new(&SHOW_EXISTING_0)).unwrap();

        let mut cloned = dec.clone();
        dec.flush();
        cloned.flush();

        let mut orig_frames = Vec::new();
        while let Some(f) = dec.receive_frame().unwrap() {
            orig_frames.push(f);
        }
        let mut cloned_frames = Vec::new();
        while let Some(f) = cloned.receive_frame().unwrap() {
            cloned_frames.push(f);
        }
        assert_eq!(orig_frames.len(), 2);
        assert_eq!(cloned_frames.len(), 2);
        assert!(
            cloned.allocation_peak() >= cloned_frames[0].allocation_bytes(),
            "klonlanmış çözücünün tepe bütçesi çözülen kareleri eksiksiz yansıtmalı"
        );
    }

    /// Kare hattı dışında (`n_fc = 1`) anahtar kareyi gösteren `show_existing_frame` yedi yuvaya hazır
    /// vaat kurar; bütçe tabanı sayımı bunları kilitsiz özetten okur. Özet her paketten sonra kilitli
    /// okumayla aynı olmalı, kopya da özeti korumalı. Akış: Argon `test15240`.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn hazir_vaat_ozeti_kilitli_okumayla_ayni() {
        use super::HazirOzet;
        let yol = crate::decode::mt_testleri::argon().join("profile2_core/streams/test15240.obu");
        if !crate::on_kosul::akis(
            "av1oxide::api::decoder::hazir_vaat_ozeti_kilitli_okumayla_ayni",
            &yol,
        ) {
            return;
        }
        let denetle = |dec: &Decoder| -> usize {
            let mut ozetli = 0usize;
            for i in 0..8 {
                if let Some(oz) = dec.slot_promises.ozet(i) {
                    ozetli += 1;
                    let vaat = dec.slot_promises[i].as_ref().expect("özetli yuva boş");
                    assert_eq!(vaat.ready_ile(HazirOzet::of), Some(oz), "yuva {i}");
                }
            }
            ozetli
        };
        let paketler = crate::decode::mt_testleri::paketler(&yol);
        let mut dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        let mut en_cok = 0usize;
        for p in &paketler {
            dec.send_packet(&Packet::new(p)).unwrap();
            while dec.receive_frame().unwrap().is_some() {}
            en_cok = en_cok.max(denetle(&dec));
            // Özetli sayım, aynı vaatlerin kilitli okunmasıyla yapılan sayıma eşit olmalı.
            let ozetli = dec.kalici_bayt();
            let ozet = dec.slot_promises.ozet;
            dec.slot_promises.ozet = [None; 8];
            let kilitli = dec.kalici_bayt();
            dec.slot_promises.ozet = ozet;
            assert_eq!(ozetli, kilitli, "özetli ve kilitli taban sayımı farklı");
        }
        assert!(
            en_cok > 0,
            "akışta hazır vaat kurulmadı (anahtar kare gösterilmedi)"
        );
        denetle(&dec.clone());
    }

    #[test]
    fn elde_tutulan_referans_tek_butce_sayimina_katilir() {
        let mut dec = Decoder::new(Config::default()).unwrap();
        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let rf = dec.pixel_refs[0].as_ref().unwrap().clone();
        let taban = dec.kalici_bayt();
        assert_eq!(dec.kalici_bayt_with_ref(Some(&rf)), taban);

        dec.pixel_refs.fill(None);
        dec.slot_promises = super::Vaatler::bos();
        assert_eq!(dec.kalici_bayt() + rf.bayt(), taban);
        assert_eq!(dec.kalici_bayt_with_ref(Some(&rf)), taban);
    }

    /// Erken hata (eksik referans) başlık yuvalarını değiştirmez: kalıcı geri alma görüntüsü
    /// (önceki karelerden kalma içerikle) yenilenen yuvaları kare öncesi başlıklarına döndürür.
    /// Her ara kare için çözücü baştan kurulur, önceki paketler çözülür, piksel referansları
    /// boşaltılır ve kare gönderilir.
    #[cfg(feature = "std")]
    #[test]
    fn erken_hatada_baslik_yuvalari_geri_yuklenir() {
        use crate::container::ivf::IvfReader;
        let yol = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf");
        let baytlar = std::fs::read(&yol).expect("akış okunmalı");
        let mut okuyucu = IvfReader::new(baytlar.as_slice()).expect("IVF başlığı");
        let mut paketler = Vec::new();
        let mut tampon = Vec::new();
        while let Some(pts) = okuyucu.read_packet_into(&mut tampon).expect("paket") {
            paketler.push((tampon.clone(), pts));
        }
        let mut hatali = 0usize;
        for k in 1..paketler.len().min(8) {
            let mut dec = Decoder::new(Config {
                n_threads: 1,
                max_frame_delay: 1,
                ..Config::default()
            })
            .unwrap();
            for (p, pts) in &paketler[..k] {
                dec.send_packet(&Packet::with_timestamp(p, *pts)).unwrap();
                while dec.receive_frame().unwrap().is_some() {}
            }
            let refs_once = dec.parse.header_state.refs().clone();
            let showable_once: Vec<bool> =
                (0..8).map(|i| dec.parse.header_state.showable(i)).collect();
            dec.pixel_refs.fill(None);
            let (p, pts) = &paketler[k];
            if dec.send_packet(&Packet::with_timestamp(p, *pts)).is_err() {
                hatali += 1;
                assert_eq!(
                    dec.parse.header_state.refs(),
                    &refs_once,
                    "paket {k}: yuvalar değişti"
                );
                let showable: Vec<bool> =
                    (0..8).map(|i| dec.parse.header_state.showable(i)).collect();
                assert_eq!(showable, showable_once, "paket {k}: showable değişti");
            }
        }
        assert!(
            hatali > 0,
            "hiçbir kare eksik referansla erken hata vermedi"
        );
    }

    #[test]
    fn basarisiz_referans_yuvasi_c_tamponunu_canli_tutmaz() {
        use crate::frame::{BitDepth, ChromaFormat};
        use crate::thread::FrameSlot;

        let mut dec = Decoder::new(Config::default()).unwrap();
        let slot = FrameSlot::pending(1, 1, ChromaFormat::Monochrome, BitDepth::Eight, 7);
        dec.slot_promises.yaz(0, Some(slot.clone()));
        assert!(dec.has_ref_slot_prealloc_id(7));
        slot.mark_failed();
        assert!(!dec.has_ref_slot_prealloc_id(7));
    }

    /// Erken iskeletin kesinleşmediği bilgisi referansla aynı kilitte gelir: kare, bütün hücreleri
    /// tamamlandıktan sonra hata verse de bağımlısı yuvanın son durumuna bakmak zorundadır.
    #[test]
    fn erken_alinan_referans_kesinlesmemis_sayilir() {
        use crate::thread::FrameSlot;
        use alloc::sync::Arc;
        use core::sync::atomic::AtomicBool;

        let mut dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .unwrap();
        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        let rf = dec.pixel_refs[0].clone().expect("anahtar kare referansı");
        let iptal = AtomicBool::new(false);
        let slot = FrameSlot::pending(rf.pic.width, rf.pic.height, rf.chroma, rf.bd, 0);
        slot.publish_early(Arc::clone(&rf));
        assert!(matches!(slot.wait_early(&iptal), Some((_, false))));
        slot.mark_failed();
        assert!(slot.wait(&iptal).is_none());
        assert!(slot.wait_early(&iptal).is_none());
        assert!(matches!(
            FrameSlot::ready(rf).wait_early(&iptal),
            Some((_, true))
        ));
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn ucus_sirasinda_acilan_tanilama_yeni_gorevleri_kaydeder() {
        let mut dec = Decoder::new(Config {
            n_threads: 2,
            max_frame_delay: 2,
            ..Config::default()
        })
        .unwrap();
        dec.set_capi_strict_frame_delay(true);
        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        assert_eq!(dec.in_flight.len(), 1);
        dec.set_collect_diagnostics(true);

        assert!(dec.clone().decoded_tool_counts().is_empty());
        assert!(dec.retire_front_in_flight(true).unwrap());
        assert_eq!(dec.decoded_tools.capacity(), 0);

        dec.send_packet(&Packet::new(T35_PKT_1X1)).unwrap();
        assert!(dec.retire_front_in_flight(true).unwrap());
        assert_eq!(dec.decoded_tool_counts().len(), 1);
        assert_eq!(dec.decoded_frames(), 2);
    }
}
